"""V4 label overlay: share existing V2 observations, never regenerate or overwrite them."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from loader import PreparedShard, TARGET_DTYPE, _manifest, _paths, _publish, open_prepared, _log

VERSION = 1
PREFIX = "v2-15hz-idm-v4"
MODEL = "idm-human-v4/part3-pilot-v1/mixed/best.pt"
ACTION_HASH = "e3cd0f5c5045201232a3625f394508540ee53800ec2c1acf271e86eea2bfd495"


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def overlay_path(base):
    return base.path.with_name(base.path.name + ".idm-v4")


def _base_identity(base, m):
    # Protect against replacing/reordering the base cache after target conversion.
    return {
        "manifest_sha256": file_sha(base.path / "manifest.json"),
        "blocks": [
            [b["id"], b["rows"], (base.path / f"{b['id']:05d}.targets.npy").stat().st_mtime_ns]
            for b in m["blocks"]
        ],
    }


def check_overlay(shard, m=None):
    m = _manifest(shard.path) if m is None else m
    folder = Path(shard.targets_path)
    info = json.loads((folder / "manifest.json").read_text())
    if (info["version"] != VERSION or info["model"] != MODEL or info["action_sha256"] != ACTION_HASH
            or info["rows"] != shard.rows or info["base"] != _base_identity(shard, m)):
        raise ValueError(f"Stale V4 target overlay: {folder}")
    if len(info["blocks"]) != len(m["blocks"]):
        raise ValueError(f"Missing V4 target blocks: {folder}")
    for a, b in zip(info["blocks"], m["blocks"]):
        p = folder / f"{b['id']:05d}.targets.npy"
        if (a["id"], a["rows"]) != (b["id"], b["rows"]) or not p.is_file() or p.stat().st_size != a["bytes"]:
            raise ValueError(f"Invalid V4 target block: {p}")
    return info


def _load_ready(base):
    shard = PreparedShard(base.path, base.rows, overlay_path(base))
    check_overlay(shard)
    return shard


def replace_block(old, y, table, mapping, remap_targets):
    """Gather by saved source row/perspective, and reapply identical jump repair.

    The original prepared V2 targets already record whether correction was
    applied. Its corrected hard action encodes the required jump bit exactly.
    Recovering that bit avoids rebuilding mechanics or reading raw states.
    """
    if old.dtype != TARGET_DTYPE:
        raise ValueError("Unexpected original target dtype")
    rows, view = old["row"], old["perspective"]
    if (rows < 0).any() or (rows >= len(y["valid"])).any() or (view > 1).any():
        raise ValueError("Invalid source row/perspective in base block")
    if not y["valid"][rows].all():
        raise ValueError("A previously trained V2 example has no valid V4 label")
    repaired = old["label_corrected"]
    force = np.full(len(old), -1, np.int8)
    force[repaired] = table[old["top1"][repaired], 5].astype(np.int8)
    if repaired.any():
        assert np.array_equal(mapping[force[repaired], old["original_top1"][repaired]], old["top1"][repaired])
    if not np.array_equal(old["top1"][~repaired], old["original_top1"][~repaired]):
        raise ValueError("Uncorrected V2 targets inconsistent")

    original = y["top1"][rows, view].astype(np.int64)
    ids = y["topk_ids"][rows, view].astype(np.int64)
    probs = y["topk_probs"][rows, view].astype(np.float32)
    hard, ids, probs = remap_targets(original, ids, probs, force, mapping)
    conf = y["conf"][rows, view].astype(np.float32)
    conf[repaired] = (probs[repaired] * (ids[repaired] == hard[repaired, None])).sum(-1)
    if (hard >= 279).any() or (ids >= 279).any() or (hard < 0).any() or (ids < 0).any():
        raise ValueError("Invalid V4 action ID")
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs.sum(-1) <= 0).any():
        raise ValueError("Invalid V4 probability")
    result = np.empty(len(old), dtype=TARGET_DTYPE)
    result["row"], result["perspective"] = rows, view
    result["label_corrected"], result["original_top1"] = repaired, original
    result["top1"], result["topk_ids"], result["topk_probs"], result["confidence"] = hard, ids, probs, conf
    return result


def build_overlay(base, label_path, meta_path, remote_row, checkpoint_sha, local_sources):
    from bc_loader import read_targets, load_action_table, jump_mapping, remap_targets

    m = _manifest(base.path)
    side = json.loads(meta_path.read_text())
    if (side["checkpoint"]["checkpoint_sha256"] != checkpoint_sha
            or side["valid_policy"] != "exact_v2_valid_mask"
            or side["payload_digest"] != remote_row["payload_digest"]
            or side["source_shard"] != remote_row["name"]
            or side["rows"] != remote_row["rows"]
            or side["valid_rows"] != remote_row["valid_rows"]):
        raise ValueError("V4 sidecar does not match completed relabel manifest")
    digest = remote_row["payload_digest"]
    if label_path.stat().st_size != digest["size"] or file_sha(label_path) != digest["sha256"]:
        raise ValueError(f"V4 label checksum mismatch: {label_path}; remove only this cached download and retry")
    for p, field in local_sources:
        if p.is_file() and file_sha(p) != side[field]:
            raise ValueError(f"Original source does not match V4 relabel input: {p}")
    n = side["rows"]
    y = read_targets(label_path, n, manifest=meta_path, source=remote_row["name"], table_hash=ACTION_HASH)
    table = load_action_table()
    mapping = jump_mapping(table)
    target = overlay_path(base)
    tmp = target.with_name(target.name + ".partial-" + uuid.uuid4().hex)
    tmp.mkdir()
    blocks = []
    count = 0
    corrected = 0
    try:
        for b in m["blocks"]:
            name = f"{b['id']:05d}.targets.npy"
            old = np.load(base.path / name, mmap_mode="r", allow_pickle=False)
            if old.shape != (b["rows"],):
                raise ValueError("Base block/manifest mismatch")
            new = replace_block(old, y, table, mapping, remap_targets)
            corrected += int(new["label_corrected"].sum())
            np.save(tmp / name, new, allow_pickle=False)
            blocks.append({"id": b["id"], "rows": b["rows"], "bytes": (tmp / name).stat().st_size})
            count += len(new)
            del old, new
        if count != base.rows:
            raise ValueError("V4 sample count differs from V2")
        info = dict(version=VERSION, model=MODEL, action_sha256=ACTION_HASH,
                    checkpoint_sha256=checkpoint_sha, labels_sha256=digest["sha256"],
                    rows=count, corrected=corrected, base=_base_identity(base, m), blocks=blocks)
        (tmp / "manifest.json").write_text(json.dumps(info, indent=2))
        check_overlay(PreparedShard(base.path, base.rows, tmp), m)
        _publish(tmp, target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _log(f"V4 READY {base.path.name} | {count:,} samples | {corrected:,} jump repairs | reused observations")
    return _load_ready(base)


def prepare_v4_shards(loader, rank, indices, *, workers=2):
    indices = list(dict.fromkeys(indices))
    if not indices or not 1 <= workers:
        raise ValueError("Need indices and positive worker count")
    bases = {i: open_prepared(rank, i, loader.root) for i in indices}
    ready = {}
    for i, base in bases.items():
        if overlay_path(base).exists():
            ready[i] = _load_ready(base)
    pending = [i for i in indices if i not in ready]
    _log(f"V4 | {len(indices)} shards | {len(ready)} target overlays cached | all observations cached")
    if not pending:
        return [ready[i] for i in indices]

    label_dir = loader.root / rank / "labels_v4"
    # The completion marker is tiny and is the authoritative list of committed
    # payload hashes. Use a unique temporary name to avoid a stale cached marker.
    marker = label_dir / ("relabel_complete-" + uuid.uuid4().hex + ".json")
    loader._authenticate()
    try:
        loader.download(f"{PREFIX}/{rank}/relabel_complete.json", marker)
        report = json.loads(marker.read_text())
    finally:
        marker.unlink(missing_ok=True)
    meta = report["manifest"]
    if (report["status"] != "complete" or meta["checkpoint"] != MODEL
            or meta["action_sha256"] != ACTION_HASH or meta["output_prefix"] != f"{PREFIX}/{rank}"
            or meta["valid_policy"] != "exact_v2_valid_mask"):
        raise ValueError("Unexpected V4 relabel completion manifest")
    checkpoint_sha = meta["checkpoint_sha256"]
    expected = {r["name"]: r for r in report["shards"]}
    if any(f"shard_{i:05d}.zst" not in expected for i in indices):
        raise ValueError("Some requested shards are not in the verified V4 completion report")
    for i, shard in ready.items():
        info = check_overlay(shard)
        if (info["checkpoint_sha256"] != checkpoint_sha or
                info["labels_sha256"] != expected[f"shard_{i:05d}.zst"]["payload_digest"]["sha256"]):
            raise ValueError(f"Cached overlay differs from committed labels: {shard.targets_path}")

    def download(i):
        stem = f"shard_{i:05d}"
        paths = [label_dir / (stem + e) for e in (".idm.npz.zst", ".idm.json")]
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(loader.download, f"{PREFIX}/{rank}/{p.name}", p) for p in paths]
            nbytes = sum(t.result() for t in tasks)
        _log(f"V4 DL {stem} | {nbytes/1e6:.1f} MB | {time.monotonic()-start:.1f}s")
        return paths

    # One downloading shard, one target conversion. No duplicated obs allocation.
    with ThreadPoolExecutor(max_workers=1) as dl:
        future = dl.submit(download, pending[0])
        for j, i in enumerate(pending):
            label, side = future.result()
            if j+1 < len(pending):
                future = dl.submit(download, pending[j+1])
            stem = f"shard_{i:05d}"
            states, v2labels, _, _ = _paths(loader.root, rank, i)
            sources = [(states / (stem+".zst"), "source_state_sha256"),
                       (states / (stem+".json"), "source_meta_sha256"),
                       (v2labels / (stem+".idm.npz.zst"), "v2_labels_sha256")]
            ready[i] = build_overlay(bases[i], label, side, expected[stem+".zst"], checkpoint_sha, sources)
            _log(f"V4 progress {len(ready)}/{len(indices)}")
    return [ready[i] for i in indices]
