"""Is car pitch/roll flipped in the raw v2-15hz replay shards? Read-only, CPU only.

Run from the RocketPreTrain folder, in its venv:
    python remote/check_orientation.py
    python remote/check_orientation.py path/to/shard_00003.zst
Needs only numpy and zstandard.
"""
import json
import sys
from pathlib import Path

import numpy as np
import zstandard as zstd

MAX_ROWS = 1_000_000


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        found = sorted(Path("data/gc/states").glob("shard_*.zst"))
        if not found:
            sys.exit("No shards in data/gc/states. Pass the path to a shard .zst file.")
        path = found[0]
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
    print(f"{path.name}: {rows:,} rows, {wall.sum():,} wall-driving samples, {climb.sum():,} climbing/descending")
    if wall.sum() < 100 or climb.sum() < 50:
        sys.exit("Too few wall samples for a verdict. Try another shard.")
    inward = -np.sign(pos[:, 0]) * up[:, 0]
    raw_in = float((inward[wall] > 0).mean())
    direction = unit(vel[climb])
    raw_dot = float(np.median((fwd[climb] * direction).sum(1)))
    fix_dot = float(np.median((fwd[climb] * [1, 1, -1] * direction).sum(1)))
    print(f"Roof points into the arena:       raw {raw_in:7.1%} | with fix {1 - raw_in:7.1%}   (should be ~100%)")
    print(f"Nose vs travel direction (median): raw {raw_dot:+.3f} | with fix {fix_dot:+.3f}   (should be ~+1)")
    if raw_in < .1 and fix_dot > .9 > raw_dot:
        print("VERDICT: FLIPPED. The raw shard needs the pitch/roll fix.")
    elif raw_in > .9 and raw_dot > .9 > fix_dot:
        print("VERDICT: NOT FLIPPED. The raw shard is already correct.")
    else:
        print("VERDICT: UNCLEAR. Send Claude this output.")


if __name__ == "__main__":
    main()
