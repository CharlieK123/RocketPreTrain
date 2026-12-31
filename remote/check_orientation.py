"""Is car pitch/roll flipped in the v2-15hz replay data? Read-only, CPU only.

Checks one raw shard and, separately, the prepared observations the BC models were
trained on. Finds both by itself, or takes the path of one raw shard:
    python remote/check_orientation.py
    python remote/check_orientation.py path/to/shard_00003.zst
Needs only numpy and zstandard.
"""
import json
import os
import string
import sys
import time
from pathlib import Path

import numpy as np
import zstandard as zstd

MAX_ROWS = 1_000_000
SEARCH_SECONDS = 240
SKIP = {"windows", "program files", "program files (x86)", "programdata", "appdata",
        "node_modules", ".venv", "venv", ".git", "__pycache__", "site-packages",
        "$recycle.bin", "system volume information", ".claude-runner"}


def is_raw_shard(path):
    try:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return meta["dtype"] == "float16" and len(meta["feature_names"]) == 70
    except (OSError, ValueError, KeyError, TypeError):
        return False


def search(roots):
    """Walk roots in order. Stop at the first root holding replay data."""
    shards, prepared, other = [], [], 0
    seen = set()
    deadline = time.monotonic() + SEARCH_SECONDS
    for label, root in roots:
        if not root.is_dir():
            continue
        print(f"Searching {label}...", flush=True)
        for folder, dirs, files in os.walk(root):
            if time.monotonic() > deadline:
                print("Stopped searching: time limit reached.")
                return shards, prepared, other
            key = os.path.normcase(os.path.abspath(folder))
            if key in seen:
                dirs[:] = []
                continue
            seen.add(key)
            dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP)
            for name in sorted(files):
                path = Path(folder, name)
                if name.endswith(".obs.npy"):
                    prepared.append(path)
                elif name.endswith(".zst") and not name.endswith(".idm.npz.zst"):
                    if is_raw_shard(path):
                        shards.append(path)
                    else:
                        other += 1
        if shards or prepared:
            break
    return shards, prepared, other


def places():
    here, home = Path.cwd(), Path.home()
    out = [("the RocketPreTrain folder", here), ("the folder above it", here.parent),
           ("the home folder", home)]
    if os.name == "nt":
        out += [(f"drive {d}:", Path(f"{d}:/")) for d in string.ascii_uppercase
                if os.path.exists(f"{d}:/")]
    return out


def verdict(name, inward, raw_dot, fix_dot):
    """Print the evidence. True only when the orientation is clearly correct."""
    raw_in = float((inward > 0).mean())
    print(f"Roof points into the arena:       as stored {raw_in:7.1%} | with fix {1 - raw_in:7.1%}   (should be ~100%)")
    print(f"Nose vs travel direction (median): as stored {raw_dot:+.3f}" +
          (f" | with fix {fix_dot:+.3f}" if fix_dot is not None else "") + "   (should be ~+1)")
    if raw_in < .1 and raw_dot < .9 and (fix_dot is None or fix_dot > .9):
        print(f"VERDICT for {name}: FLIPPED.")
    elif raw_in > .9 and raw_dot > .9:
        print(f"VERDICT for {name}: NOT FLIPPED.")
        return True
    else:
        print(f"VERDICT for {name}: UNCLEAR.")
    return False


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)


def check_raw(path):
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    names = meta["feature_names"]
    if meta["dtype"] != "float16" or len(names) != 70:
        sys.exit("Unexpected shard format")
    rows = min(meta["shape"][0], MAX_ROWS)
    with path.open("rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
        a = np.frombuffer(r.read(rows * 140), "<f2").reshape(rows, 70).astype(np.float32)

    def col(car, field):
        return a[:, [names.index(f"{car}.{field}_{x}") for x in "xyz"]]

    pos, vel, fwd, up = (np.concatenate([col(c, k) for c in ("player", "opponent")])
                         for k in ("pos", "vel", "fwd", "up"))
    dead = np.concatenate([a[:, names.index(f"{c}.demolished")] for c in ("player", "opponent")])
    vel = vel / 10
    speed = np.linalg.norm(vel, axis=1)
    # Cars driving on a side wall: close to it, well above the floor curve, and
    # with the roof axis roughly horizontal. No assumption about its sign.
    wall = ((dead < .5) & (np.abs(pos[:, 0]) > 4096 - 30) & (np.abs(pos[:, 0]) < 4096)
            & (np.abs(pos[:, 1]) < 2500) & (pos[:, 2] > 400) & (pos[:, 2] < 1600)
            & (np.abs(up[:, 0]) > .9))
    climb = wall & (speed > 500) & (np.abs(vel[:, 2]) > .6 * speed)
    print(f"\nRAW SHARD {path.name}: {rows:,} rows, {wall.sum():,} wall-driving samples, "
          f"{climb.sum():,} climbing/descending")
    if wall.sum() < 100 or climb.sum() < 50:
        print("Too few wall samples for a verdict.")
        return
    direction = unit(vel[climb])
    verdict("the raw shard", (-np.sign(pos[:, 0]) * up[:, 0])[wall],
            float(np.median((fwd[climb] * direction).sum(1))),
            float(np.median((fwd[climb] * [1, 1, -1] * direction).sum(1))))


def check_prepared(files):
    """Observation columns: 0:3 position, 3:6 car-local velocity, 9:12 forward, 12:15 up."""
    parts, rows = [], 0
    for path in files:
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        # Exact Nexto data is stored as obs.npy, so it never matches *.obs.npy here.
        if x.ndim != 2 or x.shape[1] != 234:
            continue
        parts.append(np.array(x[:, :15], dtype=np.float32))
        rows += len(x)
        if rows >= MAX_ROWS:
            break
    if not parts:
        print("\nNo prepared replay observations to check.")
        return False
    x = np.concatenate(parts)
    pos, vel, fwd, up = x[:, :3] * [4096, 6000, 2044], x[:, 3:6] * 2300, x[:, 9:12], x[:, 12:15]
    speed = np.linalg.norm(vel, axis=1)
    wall = ((np.abs(pos[:, 0]) > 4096 - 30) & (np.abs(pos[:, 0]) < 4096) & (np.abs(pos[:, 1]) < 2500)
            & (pos[:, 2] > 400) & (pos[:, 2] < 1600) & (np.abs(up[:, 0]) > .9))
    climb = wall & (speed > 500) & (np.abs(fwd[:, 2]) > .6)
    print(f"\nPREPARED TRAINING DATA: {rows:,} rows, {wall.sum():,} wall-driving samples, "
          f"{climb.sum():,} climbing/descending")
    if wall.sum() < 100 or climb.sum() < 50:
        print("Too few wall samples for a verdict.")
        return False
    return verdict("the training data", (-np.sign(pos[:, 0]) * up[:, 0])[wall],
            float(np.median(vel[climb, 0] / speed[climb])), None)


def main():
    if len(sys.argv) > 1:
        check_raw(Path(sys.argv[1]))
        return
    data = Path("data")
    print("In data/:", ", ".join(sorted(p.name for p in data.iterdir())) if data.is_dir() else "no data folder")
    shards, prepared, other = search(places())
    print(f"Found {len(shards)} raw shards, {len(prepared)} prepared blocks, {other} other .zst files.")
    if shards:
        print("Raw shards are in:", *sorted({str(p.parent) for p in shards}), sep="\n  ")
        check_raw(shards[0])
    if prepared:
        print("\nPrepared blocks are in:", *sorted({str(p.parent) for p in prepared})[:12], sep="\n  ")
        check_prepared(prepared)
    if not shards and not prepared:
        sys.exit("No replay data found on this PC.")


if __name__ == "__main__":
    main()
