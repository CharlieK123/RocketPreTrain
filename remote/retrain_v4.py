"""Rebuild the ten GC shards with the orientation fix, retrain V4, compare with old V4.

Checks everything it can before writing or using the GPU. Existing data and
checkpoints are only read. Safe to run again: finished shards and a finished
checkpoint are reused.
"""
import argparse
import itertools
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SHARDS = 10
SHARD_BYTES = 3.2e9  # new observations + V2 targets + V4 targets + mechanics cache


def stage(text):
    print(f"\n=== {text}", flush=True)


def find_data():
    for data in (Path("data"), Path("RocketPreTrain/data")):
        if (data / "gc/states/shard_00000.zst").is_file():
            return data.resolve()
    if any(Path("data/processed").glob("*/gc/shard_*")):  # a rented machine that only got prepared rows (keep.py)
        return Path("data").resolve()
    sys.exit("No replay shards found.")


def find_old(data):
    """The pre-fix prepared cache, used as the reference for rows and V4 label hashes."""
    from loader import _signature
    for folder in sorted((data / "processed").glob("*/gc")):
        if folder.parent.name != _signature() and (folder / "shard_00000/manifest.json").is_file():
            return folder
    return None


def find_bots(folder, epochs=1):
    """Checkpoints to compare, by name. folder holds the replay data and V4 checkpoints."""
    bots = {"new V4": folder / f"checkpoint_v4_orientfix_{epochs}.pt", "old V4": folder / f"checkpoint_v4_{epochs}.pt"}
    for root in (Path.cwd(), folder):
        nexto = root / "checkpoints/nexto_exact/epoch_001.pt"
        if nexto.is_file():
            bots["Nexto BC"] = nexto
            break
    return bots


def v4_label_files(data, old, i):
    """Local V4 labels whose hashes match the overlay verified for the old V4 run, else None."""
    from v4_targets import file_sha
    label, side = (data / "gc/labels_v4" / f"shard_{i:05d}{e}" for e in (".idm.npz.zst", ".idm.json"))
    marker = old / f"shard_{i:05d}.idm-v4/manifest.json" if old else None
    if not (marker and marker.is_file() and label.is_file() and side.is_file()):
        return None
    info, meta = json.loads(marker.read_text()), json.loads(side.read_text())
    if (meta["payload_digest"]["sha256"] != info["labels_sha256"]
            or meta["checkpoint"]["checkpoint_sha256"] != info["checkpoint_sha256"]
            or file_sha(label) != info["labels_sha256"]):
        return None
    row = {"name": meta["source_shard"], "rows": meta["rows"], "valid_rows": meta["valid_rows"],
           "payload_digest": meta["payload_digest"]}
    return label, side, row, info["checkpoint_sha256"]


def check_spin(shard):
    """Recorded spin must match how the corrected orientation actually changes."""
    import zstandard as zstd
    from bc_loader import fix_orientation, read_meta, usable
    rows = min(read_meta(shard)["shape"][0], 400_000)
    with shard.open("rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
        a = np.frombuffer(r.read(rows * 140), "<f2").reshape(rows, 70).astype(np.float32)
    dt = a[1:, 69]

    def correlation(a):
        measured, recorded = [], []
        for c in (a[:, 10:36], a[:, 36:62]):
            basis = c[:, 9:18].reshape(-1, 3, 3)  # rows are forward, right, up
            turn = np.einsum("nki,nkj->nij", basis[1:], basis[:-1])  # world rotation t -> t+1
            angle = np.arccos(np.clip((np.trace(turn, axis1=1, axis2=2) - 1) / 2, -1, 1))
            ok = usable(c)
            spin = (c[1:, 6:9] + c[:-1, 6:9]) / 2000
            ok = (ok[1:] & ok[:-1] & (dt > .03) & (dt < .15) & (angle > .02) & (angle < 1.5)
                  & (np.linalg.norm(spin, axis=1) > .5))
            axis = np.stack((turn[:, 2, 1] - turn[:, 1, 2], turn[:, 0, 2] - turn[:, 2, 0],
                             turn[:, 1, 0] - turn[:, 0, 1]), 1)[ok]
            measured.append(axis / (2 * np.sin(angle[ok]))[:, None] * (angle[ok] / dt[ok])[:, None])
            recorded.append(spin[ok])
        m, r = np.concatenate(measured), np.concatenate(recorded)
        return [float(np.corrcoef(m[:, k], r[:, k])[0, 1]) for k in range(3)], len(m)

    before, _ = correlation(a)
    after, n = correlation(fix_orientation(a))
    print(f"Recorded spin vs actual turning, x/y/z correlation over {n:,} samples:")
    print("  as stored  " + "  ".join(f"{v:+.2f}" for v in before))
    print("  with fix   " + "  ".join(f"{v:+.2f}" for v in after), flush=True)
    if min(after) < .6:
        sys.exit("STOPPED: spin does not agree with the corrected orientation. Nothing was written.")


def compare_with_old(old, shards):
    """Same rows, same order, same labels. Only the observations may differ."""
    from loader import _manifest
    rows = wrong = aimed_wrong = 0
    for shard in shards:
        before, after = old / shard.path.name, shard.path
        blocks = _manifest(after)["blocks"]
        if len(json.loads((before / "manifest.json").read_text())["blocks"]) != len(blocks):
            sys.exit(f"STOPPED: {shard.path.name} is split into a different number of blocks than before.")
        for b in {0, len(blocks) // 2, len(blocks) - 1}:
            x, y = (np.load(p / f"{b:05d}.targets.npy", mmap_mode="r") for p in (before, after))
            if x.shape != y.shape or x.tobytes() != y.tobytes():
                sys.exit(f"STOPPED: {shard.path.name} rows or labels changed, expected only observations to.")
            x, y = (np.load(p / f"{b:05d}.obs.npy", mmap_mode="r")[::8].astype(np.float32)
                    for p in (before, after))
            wrong += int((np.abs(x - y).max(1) > .1).sum())
            u, v = (z[:, 48:51] / np.maximum(np.linalg.norm(z[:, 48:51], axis=1, keepdims=True), 1e-6)
                    for z in (x, y))
            aimed_wrong += int(((u * v).sum(1) < np.cos(np.radians(15))).sum())
            rows += len(x)
    print("Rows, order and labels are identical to the old run.")
    print(f"Old training rows with at least one clearly wrong feature: {wrong / rows:.1%}")
    print(f"Old training rows with the ball direction off by over 15 degrees: {aimed_wrong / rows:.1%}")


def smoke_test(shard, device, average=0.0, mirror=False, make=None):
    """A few real batches through the real training loop, checkpoint and reload. make: builds another network than Model.
    shard: a prepared shard, or a function that gives the batches of an epoch."""
    import torch
    from loader import OBJ_LENGTHS, SCHEMA, PreparedShard, _signature
    from main import Model
    from model.train import Optimise
    make = make or Model
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        if callable(shard):
            some = lambda epoch: itertools.islice(shard(epoch), 4)
        else:
            tiny, n = Path(tmp) / "shard", 8192
            tiny.mkdir()
            block = {"id": 0}
            for key in ("obs", "targets"):
                x = np.load(shard.path / f"00000.{key}.npy", mmap_mode="r")[:n]
                np.save(tiny / f"00000.{key}.npy", x)
                block[key + "_bytes"] = (tiny / f"00000.{key}.npy").stat().st_size
            block["rows"] = n = len(x)
            (tiny / "manifest.json").write_text(json.dumps({
                "schema": SCHEMA, "signature": _signature(), "obj_lengths": OBJ_LENGTHS,
                "rows": n, "blocks": [block]}))
            some = [PreparedShard(tiny, n)]
        Optimise(epochs=1, minibatch_size=2048, shards=some, model=make(), device=device,
                 log_every=2, checkpoint_prefix=str(Path(tmp) / "smoke"), label_version="v4", average=average, mirror=mirror)
        saved = torch.load(Path(tmp) / "smoke_1.pt", map_location="cpu", weights_only=True)
        for weights in ("model", "average") if average else ("model",):
            make().load_state_dict(saved[weights], strict=True)
            if not all(torch.isfinite(v).all() for v in saved[weights].values()):
                sys.exit("STOPPED: the short training test produced non-finite weights.")
    print("Training, saving and reloading all work.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--games", type=int, default=32)
    p.add_argument("--shards", type=int, default=SHARDS)
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    from check_orientation import check_prepared
    from loader import BackblazeLoader, _paths
    from main import Model
    from model.train import Optimise
    from v4_targets import _load_ready, build_overlay, overlay_path
    import compare_bots

    stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("STOPPED: PyTorch cannot see the GPU.")
    print("GPU:", torch.cuda.get_device_name() if args.device == "cuda" else "none (test run)")
    data = find_data()
    old = find_old(data)
    folder = data.parent
    indices = range(args.shards)
    # Only one job runs at a time, so unfinished folders here are from an interrupted one.
    for leftover in _paths(data, "gc", 0)[3].parent.glob("*.partial-*"):
        print(f"Removing unfinished {leftover.name}")
        shutil.rmtree(leftover, ignore_errors=True)
    missing = sum(not _paths(data, "gc", i)[3].exists() for i in indices)
    free, need = shutil.disk_usage(data).free, missing * SHARD_BYTES + 2e9
    print(f"Free disk space: {free / 1e9:.0f} GB. This needs up to {need / 1e9:.0f} GB.")
    if free < need:
        sys.exit("STOPPED: not enough free disk space.")
    labels = {i: v4_label_files(data, old, i) for i in indices}
    b2 = BackblazeLoader(root=data)
    if not all(labels.values()):
        print("Some V4 labels are not cached here, so they have to come from Backblaze.")
        b2._authenticate()
    else:
        print("V4 labels found locally and their hashes match the old run.")
    check_spin(data / "gc/states/shard_00000.zst")

    stage("Rebuilding observations")
    start = time.monotonic()
    for attempt in range(3):
        try:
            shards = b2.prepare_shards("gc", indices, workers=4)
            break
        except PermissionError as e:
            if attempt == 2:
                raise
            print(f"Windows blocked a file: {e}\nTrying again. Finished shards are kept.", flush=True)
    print(f"Took {(time.monotonic() - start) / 60:.1f} minutes")
    if old:
        compare_with_old(old, shards)
    if not check_prepared(sorted(shards[0].path.glob("*.obs.npy"))):
        sys.exit("STOPPED: the rebuilt data did not pass the orientation check.")

    stage("Adding V4 labels")
    if all(labels.values()):
        ready = []
        for i, base in zip(indices, shards):
            if overlay_path(base).exists():
                ready.append(_load_ready(base))
                continue
            label, side, row, checkpoint = labels[i]
            states, v2, _, _ = _paths(data, "gc", i)
            stem = f"shard_{i:05d}"
            sources = [(states / (stem + ".zst"), "source_state_sha256"),
                       (states / (stem + ".json"), "source_meta_sha256"),
                       (v2 / (stem + ".idm.npz.zst"), "v2_labels_sha256")]
            ready.append(build_overlay(base, label, side, row, checkpoint, sources))
        shards = ready
    else:
        shards = b2.prepare_v4_shards("gc", indices)
    print(f"Training rows: {sum(s.rows for s in shards):,}")

    prefix = folder / "checkpoint_v4_orientfix"
    new = Path(f"{prefix}_{args.epochs}.pt")
    if new.exists():
        stage(f"{new.name} already exists, skipping training")
    else:
        stage("Short training test")
        smoke_test(shards[0], args.device)
        stage(f"Training V4 for {args.epochs} epoch(s)")
        torch.manual_seed(67)
        start = time.monotonic()
        Optimise(epochs=args.epochs, minibatch_size=2048, shards=shards, model=Model(), device=args.device,
                 log_every=200, checkpoint_prefix=str(prefix), label_version="v4")
        print(f"Took {(time.monotonic() - start) / 60:.1f} minutes. Saved next to the data folder.")

    stage("Matches")
    loaded = {}
    for name, path in find_bots(folder, args.epochs).items():
        if path.is_file():
            loaded[name] = compare_bots.Bot(path, args.device)
        else:
            print(f"{name}: {path.name} not found, skipping its matches")
    print(f"Epoch {args.epochs} of each V4 run. Actions are sampled, as in the old viewer.")
    for a, b in (("old V4", "new V4"), ("Nexto BC", "old V4"), ("Nexto BC", "new V4")):
        if a in loaded and b in loaded:
            start = time.monotonic()
            goals, stats = compare_bots.play(loaded[a], loaded[b], args.games,
                                             steps=args.steps or compare_bots.STEPS)
            compare_bots.report([a, b], goals, stats)
            print(f"  ({(time.monotonic() - start) / 60:.1f} minutes)", flush=True)


if __name__ == "__main__":
    main()
