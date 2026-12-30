"""Fast, resumable Backblaze staging + offline BC observations.

Replace your project's loader.py. Keep bc_loader.py, actions_279.csv and
model/observation.py alongside the project as before. Run the CLI from a
terminal, not from a module imported by an unguarded Windows main.py.

pip install b2sdk
python loader.py --rank gc --start 0 --count 2 --workers 2

This writes uncompressed, memory-mapped FP16 observations and aligned labels.
No network, RocketSim, observation conversion or IDM correction in training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass
from getpass import getpass
from pathlib import Path

import numpy as np

BUCKET = "BC-data-rl"
SCHEMA = 1
OBJ_LENGTHS = (26, 22, 9, 7, 170)
OBS_DIM = sum(OBJ_LENGTHS)
BLOCK_ROWS = 65536
PROJECT = Path(__file__).resolve().parent

# Store corrected probabilities losslessly in float32. IDs fit in uint16.
TARGET_DTYPE = np.dtype([
    ("top1", "<u2"), ("topk_ids", "<u2", (16,)),
    ("topk_probs", "<f4", (16,)), ("confidence", "<f4"),
    ("original_top1", "<u2"), ("label_corrected", "?"),
    ("row", "<i8"), ("perspective", "u1"),
])


def _log(message):
    print(message, flush=True)


def _publish(scratch, target, patience=300):
    """Rename finished work into place, never over existing work.

    Windows refuses the rename while another program (virus scanner, search
    indexer) has one of the new files open, so wait for it to let go.
    """
    deadline, delay = time.monotonic() + patience, .1
    while True:
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
        try:
            scratch.rename(target)
            return
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            if delay == .1:
                _log(f"BUSY  {target.name} | another program is using the new files, waiting")
            time.sleep(delay)
            delay = min(delay * 2, 5)


def _signature():
    # Changing observation/loader/action definitions produces a new cache,
    # rather than silently mixing incompatible samples.
    h = hashlib.sha256(str(SCHEMA).encode())
    for p in (PROJECT / "bc_loader.py", PROJECT / "model" / "observation.py",
              PROJECT / "actions_279.csv"):
        h.update(p.read_bytes())
    h.update(repr(OBJ_LENGTHS).encode())
    h.update(repr(TARGET_DTYPE.descr).encode())
    return h.hexdigest()[:20]


def _paths(root, rank, index):
    if not rank or rank in (".", "..") or not rank.replace("-", "").isalnum():
        raise ValueError("Invalid rank folder")
    if index < 0:
        raise ValueError("Negative shard index")
    stem = f"shard_{index:05d}"
    root = Path(root).resolve()
    return (root / rank / "states", root / rank / "labels",
            root / rank / "cache", root / "processed" / _signature() / rank / stem)


def _manifest(folder):
    folder = Path(folder)
    m = json.loads((folder / "manifest.json").read_text())
    if (m["schema"] != SCHEMA or m["signature"] != _signature()
            or tuple(m["obj_lengths"]) != OBJ_LENGTHS or not m["blocks"]):
        raise ValueError(f"Incompatible/incomplete prepared shard: {folder}")
    if sum(b["rows"] for b in m["blocks"]) != m["rows"]:
        raise ValueError(f"Bad manifest: {folder}")
    if [b["id"] for b in m["blocks"]] != list(range(len(m["blocks"]))):
        raise ValueError(f"Bad block numbering: {folder}")
    for b in m["blocks"]:
        for key in ("obs", "targets"):
            file = folder / f"{b['id']:05d}.{key}.npy"
            if not file.is_file() or file.stat().st_size != b[key + "_bytes"]:
                raise ValueError(f"Missing or truncated block: {file}")
    return m


@dataclass(frozen=True)
class PreparedShard:
    path: Path
    rows: int
    targets_path: Path | None = None


def open_prepared(rank, index, root="data"):
    """Open an existing prepared shard. Never authenticates or downloads."""
    folder = _paths(root, rank, index)[3]
    m = _manifest(folder)
    return PreparedShard(folder, m["rows"])


def _write_block(directory, i, batch, builder):
    obs32 = np.concatenate(builder.from_bc(batch), axis=-1)
    n = obs32.shape[0]
    if obs32.shape != (n, OBS_DIM) or not np.isfinite(obs32).all():
        raise ValueError("Bad observation shape or nonfinite features")
    obs = obs32.astype(np.float16)
    if not np.isfinite(obs).all():
        raise ValueError("Observation overflow on FP16 conversion")

    t = np.empty(n, dtype=TARGET_DTYPE)
    for name in TARGET_DTYPE.names:
        t[name] = getattr(batch, name)
    if (np.any(t["top1"] >= 279) or np.any(t["topk_ids"] >= 279)
            or np.any(t["topk_probs"] < 0)
            or not np.isfinite(t["topk_probs"]).all()
            or np.any(t["topk_probs"].sum(-1) <= 0)):
        raise ValueError("Invalid action targets")
    a = directory / f"{i:05d}.obs.npy"
    b = directory / f"{i:05d}.targets.npy"
    np.save(a, obs, allow_pickle=False)
    np.save(b, t, allow_pickle=False)
    return {"id": i, "rows": n, "obs_bytes": a.stat().st_size,
            "targets_bytes": b.stat().st_size}


def _prepare_one(root, rank, index, block_rows):
    # Imports here, not at module import: training never requires RocketSim.
    from bc_loader import Shard, prepare_many, build_bc_loader
    from model.observation import ObservationBuilder

    states, labels, cache, output = _paths(root, rank, index)
    if output.exists():
        return open_prepared(rank, index, root)
    stem = f"shard_{index:05d}"
    shard = Shard.local(states / (stem + ".zst"), cache, labels)
    _log(f"PREP  {rank}/{index:05d} | checking/reconstructing mechanics")
    for result in prepare_many(shard.states, cache, workers=1):
        status = "cached" if result[1] == "already prepared" else "ready"
        _log(f"OBS   {rank}/{index:05d} | mechanics {status}; converting")
    builder = ObservationBuilder()
    if tuple(builder.obj_lengths) != OBJ_LENGTHS:
        raise RuntimeError("Observation dimensions changed: update OBJ_LENGTHS and encoder")

    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = output.with_name(output.name + ".partial-" + uuid.uuid4().hex)
    scratch.mkdir()
    blocks = []
    total = 0
    start = time.monotonic()
    try:
        # BC loader handles validity, perspectives, label correction. Shuffle
        # once before block creation to mix games and both perspectives.
        stream = build_bc_loader([shard], batch_size=block_rows, epoch=0,
                                 seed=67, shuffle=True, mirror=True, device=None)
        for i, batch in enumerate(stream):
            b = _write_block(scratch, i, batch, builder)
            blocks.append(b)
            total += b["rows"]
        if total == 0:
            raise RuntimeError("Shard contains no trainable examples")
        m = {"schema": SCHEMA, "signature": _signature(), "rank": rank,
             "index": index, "obj_lengths": list(OBJ_LENGTHS), "rows": total,
             "blocks": blocks, "observation_dtype": "float16",
             "mirrored": True, "correct_labels": True}
        (scratch / "manifest.json").write_text(json.dumps(m, indent=2))
        _manifest(scratch)
        # Only complete output becomes visible to training.
        _publish(scratch, output)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return PreparedShard(output, total)


class BackblazeLoader:
    def __init__(self, root="data", download_workers=3):
        self.root = Path(root).resolve()
        self.download_workers = max(1, int(download_workers))
        self._bucket = None

    def _authenticate(self):
        if self._bucket is None:
            from b2sdk.v2 import B2Api, InMemoryAccountInfo
            api = B2Api(InMemoryAccountInfo())
            key_id = os.getenv("B2_APPLICATION_KEY_ID") or input("B2 key ID: ").strip()
            key = os.getenv("B2_APPLICATION_KEY") or getpass("B2 application key: ")
            api.authorize_account("production", key_id, key)
            self._bucket = api.get_bucket_by_name(BUCKET)
            _log("B2 authenticated")
        return self._bucket

    def download(self, remote, local):
        local = Path(local)
        if local.is_file() and local.stat().st_size > 0:
            return 0
        bucket = self._authenticate()
        local.parent.mkdir(parents=True, exist_ok=True)
        temporary = local.with_name(local.name + ".part")
        try:
            bucket.download_file_by_name(remote).save_to(str(temporary))
            temporary.replace(local)
            return local.stat().st_size
        finally:
            temporary.unlink(missing_ok=True)

    def _download_shard(self, rank, index):
        states, labels, _, _ = _paths(self.root, rank, index)
        stem = f"shard_{index:05d}"
        jobs = [(f"v2-15hz/{rank}/{stem}{ext}", states / (stem + ext))
                for ext in (".zst", ".json", ".events.bin")]
        jobs += [(f"v2-15hz-idm-v2/{rank}/{stem}{ext}", labels / (stem + ext))
                 for ext in (".idm.npz.zst", ".idm.json")]
        # Authenticate in the caller before concurrent SDK calls.
        if any(not p.is_file() or p.stat().st_size == 0 for _, p in jobs):
            self._authenticate()
        start = time.monotonic()
        missing = sum(not p.is_file() or p.stat().st_size == 0 for _, p in jobs)
        if missing:
            _log(f"DL    {rank}/{index:05d} | {missing}/5 files downloading")
        with ThreadPoolExecutor(max_workers=self.download_workers) as pool:
            futures = [pool.submit(self.download, remote, local) for remote, local in jobs]
            downloaded = sum(f.result() for f in futures)
        elapsed = max(time.monotonic() - start, 1e-6)
        if downloaded:
            _log(f"DL    {rank}/{index:05d} | {downloaded/1e6:.1f} MB / {elapsed:.1f}s "
                 f"({downloaded/1e6/elapsed:.1f} MB/s)")
        else:
            _log(f"DL    {rank}/{index:05d} | cached")

    def get_shard(self, rank, index, block_rows=BLOCK_ROWS):
        """Download/prepare one shard, or reuse complete processed output."""
        if block_rows < 1:
            raise ValueError("block_rows must be positive")
        if _paths(self.root, rank, index)[3].exists():
            return open_prepared(rank, index, self.root)
        self._download_shard(rank, index)
        result = _prepare_one(self.root, rank, index, block_rows)
        _log(f"READY {rank}/{index:05d} | {result.rows:,} observations")
        return result

    def prepare_v4_shards(self, rank, indices, *, workers=2):
        """Reuse V2 observation blocks, stage only V4 targets."""
        from v4_targets import prepare_v4_shards
        return prepare_v4_shards(self, rank, indices, workers=workers)

    def prepare_shards(self, rank, indices, *, workers=2, block_rows=BLOCK_ROWS):
        """Overlap downloads and CPU reconstruction, with bounded in-flight jobs.
        On Windows call this from an if __name__ == "__main__": guard.
        """
        indices = list(dict.fromkeys(indices))
        if workers < 1 or block_rows < 1:
            raise ValueError("workers and block_rows must be positive")
        ready, pending = {}, []
        for i in indices:
            if _paths(self.root, rank, i)[3].exists():
                ready[i] = open_prepared(rank, i, self.root)
            else:
                pending.append(i)
        _log(f"Preparing {len(indices)} shards | {len(ready)} already ready | {workers} CPU workers")
        if not pending:
            return [ready[i] for i in indices]

        # Prompt on main thread if any raw file is missing. Fully cached
        # datasets can be converted offline without credentials.
        for i in pending:
            s, l, _, _ = _paths(self.root, rank, i)
            stem = f"shard_{i:05d}"
            files = [s / (stem + x) for x in (".zst", ".json", ".events.bin")]
            files += [l / (stem + x) for x in (".idm.npz.zst", ".idm.json")]
            if any(not p.is_file() or p.stat().st_size == 0 for p in files):
                self._authenticate()
                break

        running = {}
        started = {}
        with ThreadPoolExecutor(max_workers=1) as dl, ProcessPoolExecutor(max_workers=workers) as cpu:
            def collect():
                done, _ = wait(running, timeout=60, return_when=FIRST_COMPLETED)
                if not done:
                    active = ", ".join(f"{i:05d}" for i in sorted(running.values()))
                    _log(f"WAIT  {len(ready)}/{len(indices)} ready | preparing: {active}")
                for f in done:
                    i = running.pop(f)
                    ready[i] = f.result()
                    elapsed = time.monotonic() - started.pop(i)
                    _log(f"READY {len(ready)}/{len(indices)} | {rank}/{i:05d} | "
                         f"{ready[i].rows:,} observations | {elapsed:.0f}s")

            download = dl.submit(self._download_shard, rank, pending[0])
            for j, i in enumerate(pending):
                download.result()
                started[i] = time.monotonic()
                running[cpu.submit(_prepare_one, self.root, rank, i, block_rows)] = i
                # At most workers CPU jobs + one downloading shard.
                if j + 1 < len(pending):
                    download = dl.submit(self._download_shard, rank, pending[j + 1])
                while len(running) >= workers:
                    collect()
            while running:
                collect()
        return [ready[i] for i in indices]


@dataclass
class ObservationBatch:
    objects: tuple
    top1: object
    topk_ids: object
    topk_probs: object
    confidence: object
    original_top1: object
    label_corrected: object
    row: object
    perspective: object
    heat: object = None  # the temperature at which a row's move was drawn, if not 1
    held: object = None  # rows that learn the odds from before the training in place of their move, see Optimise(hold=True)
    weight: object = None  # with held: how much each row counts
    later: object = None  # numbers and odds of the moves in the player's next rows, both [rows, n, some]. No odds where there is no such row

    @property
    def soft_target_probs(self):
        return self.topk_probs / self.topk_probs.sum(-1)[..., None]

    def inputs(self):
        return self.objects


def build_obs_loader(shards, batch_size=512, *, epoch=0, seed=67,
                     shuffle=True, device=None, obs_dtype="float32", drop_last=False):
    """One training epoch. No raw state loading or observation construction.

    device=None yields NumPy arrays; device='cpu' or 'cuda' yields tensors.
    Shuffles the block order globally and samples within each block. Batches
    may be short only at the end of a block (or dropped with drop_last=True).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    dtype = np.dtype(obs_dtype)
    if dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError("obs_dtype must be float16 or float32")
    rng = np.random.default_rng([seed, epoch])
    blocks = []
    for shard in shards:
        path = Path(shard.path if isinstance(shard, PreparedShard) else shard)
        m = _manifest(path)
        target_path = path
        if isinstance(shard, PreparedShard) and shard.targets_path is not None:
            from v4_targets import check_overlay
            target_path = shard.targets_path
            check_overlay(shard, m)
        blocks.extend((path, target_path, b["id"], b["rows"]) for b in m["blocks"])
    if not blocks:
        raise ValueError("No prepared shards provided")
    if shuffle:
        rng.shuffle(blocks)

    def convert(x):
        if device is None:
            return x
        import torch
        return torch.from_numpy(np.ascontiguousarray(x)).to(device)

    splits = np.cumsum(OBJ_LENGTHS)[:-1]
    for path, target_path, block, n in blocks:
        obs = np.load(path / f"{block:05d}.obs.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(target_path / f"{block:05d}.targets.npy", mmap_mode="r", allow_pickle=False)
        if obs.shape != (n, OBS_DIM) or obs.dtype != np.float16 or labels.shape != (n,) or labels.dtype != TARGET_DTYPE:
            raise ValueError(f"Invalid prepared block {path}/{block}")
        order = rng.permutation(n) if shuffle else np.arange(n)
        for j in range(0, n, batch_size):
            ids = order[j:j + batch_size]
            if drop_last and len(ids) < batch_size:
                continue
            x = obs[ids].astype(dtype, copy=False)
            t = labels[ids]
            objects = (tuple(np.split(x, splits, axis=-1)) if device is None
                       else tuple(convert(x).split(OBJ_LENGTHS, dim=-1)))
            fields = {}
            for name in TARGET_DTYPE.names:
                v = t[name]
                if name in ("top1", "topk_ids", "original_top1", "perspective", "row"):
                    v = v.astype(np.int64)
                fields[name] = convert(v)
            yield ObservationBatch(objects=objects, **fields)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data")
    p.add_argument("--idm", choices=("v2", "v4"), default="v2")
    p.add_argument("--rank", default="gc")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--download-workers", type=int, default=3)
    p.add_argument("--block-rows", type=int, default=BLOCK_ROWS)
    a = p.parse_args()
    if a.count < 1:
        p.error("--count must be positive")
    loader = BackblazeLoader(a.root, a.download_workers)
    if a.idm == "v4":
        shards = loader.prepare_v4_shards(a.rank, range(a.start, a.start + a.count), workers=a.workers)
    else:
        shards = loader.prepare_shards(a.rank, range(a.start, a.start + a.count),
                                       workers=a.workers, block_rows=a.block_rows)
    _log(f"Ready: {len(shards)} shards, {sum(s.rows for s in shards):,} observations")


if __name__ == "__main__":
    main()
