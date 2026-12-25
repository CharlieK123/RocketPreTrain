"""Keep the best quarter of the human plays in prepared shards, and a random quarter as the control.

plays_value.pt is a small network that says from one row who is likely to score next, from -1 to 1.
It learned that from 3,200 public top-rank 1v1 games. A play is good when this value rises over about
the next second. The best quarter is taken inside 40 bins of the value, so winning and losing positions
stay as common as they were, and only what the player did with them changes.

Reads prepared shards and writes new ones that loader.build_obs_loader and model.train.Optimise take
as they are. The source shards are never changed. Safe to run again: finished shards are reused.

    python remote/pick_plays.py --data RocketPreTrain/data --shards 10
"""
import argparse
import hashlib
import json
import math
import shutil
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch import nn

GAMMA, LAMBDA, BINS = .995, .93, 40
WEIGHTS = Path(__file__).with_name("plays_value.pt")


class Value(nn.Module):
    """Who scores next: 1 = the player of this row for certain, -1 = the opponent."""
    GEOMETRY = [*range(0, 9), *range(20, 35), *range(48, 57)]
    DIRECTIONS = 20, 23, 26, 48  # own goal, their goal, opponent, ball

    def __init__(self, width):
        super().__init__()
        size = 234 + 3 * len(self.GEOMETRY) + 3 * len(self.DIRECTIONS)
        self.register_buffer("blank", torch.ones(234))  # clock, score and kickoff inputs are hidden
        self.register_buffer("mu", torch.zeros(size))
        self.register_buffer("sd", torch.ones(size))
        layers = []
        for i in range(3):
            layers += [nn.Linear(width if i else size, width), nn.LayerNorm(width), nn.GELU()]
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x):
        x = x * self.blank
        g = x[:, self.GEOMETRY]
        parts = [x, torch.tanh(4 * g), torch.tanh(16 * g), torch.tanh(64 * g)]
        for a in self.DIRECTIONS:
            forward, right, up = x[:, a], x[:, a + 1], x[:, a + 2]
            flat = torch.sqrt(forward ** 2 + right ** 2 + 1e-8)
            parts.append(torch.stack([torch.atan2(right, forward) / math.pi,
                                      torch.atan2(up, flat) / (math.pi / 2),
                                      torch.log(torch.sqrt(flat ** 2 + up ** 2) + .01)], 1))
        return torch.tanh(self.net((torch.cat(parts, 1) - self.mu) / self.sd)[:, 0])

    @classmethod
    def load(cls, path=WEIGHTS):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net = cls(saved["width"])
        net.load_state_dict(saved["model"])
        return net.eval()


def blocks_of(shard):
    """(observations, targets) of each block, both memory-mapped."""
    from loader import _manifest

    for b in _manifest(shard.path)["blocks"]:
        name = f"{b['id']:05d}"
        yield (np.load(shard.path / f"{name}.obs.npy", mmap_mode="r", allow_pickle=False),
               np.load((shard.targets_path or shard.path) / f"{name}.targets.npy", mmap_mode="r",
                       allow_pickle=False))


@torch.inference_mode()
def score(shard, net, device, size=32768):
    """Value, source row and perspective of every prepared row, in stored order."""
    values, rows, views = [], [], []
    for obs, targets in blocks_of(shard):
        for i in range(0, len(obs), size):
            x = torch.from_numpy(np.array(obs[i:i + size])).to(device).float()
            values.append(net(x).cpu().numpy())
        rows.append(np.array(targets["row"]))
        views.append(np.array(targets["perspective"]))
    return np.concatenate(values), np.concatenate(rows), np.concatenate(views)


def gains(value, row, view):
    """How much the value rises after each row, counting later rows less and less.

    A stretch ends where the next row is missing: at a goal, a reset, a demolition or the end of a
    game. The value is already close to 1 or -1 just before a goal, so the goal itself needs no extra.
    """
    order = np.lexsort((row, view))
    v, r, p = value[order].astype(np.float64), row[order], view[order]
    follows = np.r_[(r[1:] == r[:-1] + 1) & (p[1:] == p[:-1]), False]
    step = np.where(follows, GAMMA * np.r_[v[1:], 0] - v, 0).tolist()
    total, out = 0., np.empty(len(v), np.float32)
    for i, go in zip(range(len(v) - 1, -1, -1), follows[::-1].tolist()):
        total = step[i] + GAMMA * LAMBDA * total if go else 0.
        out[i] = total
    result = np.empty_like(out)
    result[order] = out
    return result


def choose(values, gain, share, seed=0):
    """The best `share` of all rows inside each bin of the value, and as many random rows, per shard."""
    v, g = np.concatenate(values), np.concatenate(gain)
    edges = np.quantile(v[::17], np.linspace(0, 1, BINS + 1)[1:-1])
    bins, limit = np.searchsorted(edges, v), np.empty(BINS)
    for j in range(BINS):
        limit[j] = np.quantile(g[bins == j], 1 - share)
    keep, rng = g > limit[bins], np.random.default_rng(seed)
    best = np.split(keep, np.cumsum([len(x) for x in values])[:-1])
    control = []
    for b in best:
        mask = np.zeros(len(b), bool)
        mask[rng.choice(len(b), int(b.sum()), replace=False)] = True
        control.append(mask)
    return {"best": best, "random": control}


def write(shard, mask, output, about, labels=None, plans=None):
    """A new prepared shard with the chosen rows of one shard.

    labels: other ones than its own, per block. plans: per row the full tank that its player is on the way to
    (errand.py) and the rows until the player's next touch (touch.py). They are written into the rows, and kept.
    """
    import errand
    import touch
    from loader import BLOCK_ROWS, PreparedShard, _manifest

    if output.exists():
        return PreparedShard(output, _manifest(output)["rows"])
    base = _manifest(shard.path)
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = output.with_name(output.name + ".partial-" + uuid.uuid4().hex)
    scratch.mkdir()
    blocks, waiting, at = [], [], 0

    def flush(least):
        nonlocal waiting
        while waiting and sum(len(x) for x, _ in waiting) >= least:
            x, t = (np.concatenate(q) for q in zip(*waiting))
            name = f"{len(blocks):05d}"
            for kind, data in (("obs", x[:BLOCK_ROWS]), ("targets", t[:BLOCK_ROWS])):
                np.save(scratch / f"{name}.{kind}.npy", data, allow_pickle=False)
            blocks.append({"id": len(blocks), "rows": len(x[:BLOCK_ROWS]),
                           **{k + "_bytes": (scratch / f"{name}.{k}.npy").stat().st_size
                              for k in ("obs", "targets")}})
            waiting = [(x[BLOCK_ROWS:], t[BLOCK_ROWS:])] if len(x) > BLOCK_ROWS else []

    try:
        for k, (obs, targets) in enumerate(blocks_of(shard)):
            m = mask[at:at + len(obs)]
            x = np.array(obs[m])
            if plans is not None:
                tank, left = plans[at:at + len(obs)][m].T
                x = touch.tell(errand.tell(x, tank), touch.spans(left))
            at += len(obs)
            waiting.append((x, np.array((labels[k] if labels else targets)[m])))
            flush(BLOCK_ROWS)
        flush(1)
        rows = sum(b["rows"] for b in blocks)
        if at != len(mask) or rows != int(mask.sum()):
            raise ValueError(f"Wrote {rows:,} of {int(mask.sum()):,} chosen rows of {shard.path}")
        if plans is not None:
            np.save(scratch / "plans.npy", plans[mask], allow_pickle=False)
        (scratch / "manifest.json").write_text(
            json.dumps({**base, "rows": rows, "blocks": blocks, "pick": about}, indent=2))
        _manifest(scratch)
        publish(scratch, output)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return PreparedShard(output, rows)


def publish(scratch, output):
    try:
        from loader import _publish
    except ImportError:  # older loader.py
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
        scratch.rename(output)
    else:
        _publish(scratch, output)


def pick(shards, processed, share=.25, device="cpu", weights=WEIGHTS):
    """{"best": [...], "random": [...]}: new prepared shards under `processed`, one per given shard."""
    source = [[str(s.path), str(s.targets_path), s.rows] for s in shards]
    code = hashlib.sha256(json.dumps([source, share, GAMMA, LAMBDA, BINS]).encode()
                          + Path(weights).read_bytes()).hexdigest()[:8]
    folder = {arm: Path(processed) / f"plays-{code}-{arm}" / "gc" for arm in ("best", "random")}
    if not all((folder[arm] / s.path.name).exists() for arm in folder for s in shards):
        net, start = Value.load(weights).to(device), time.monotonic()
        values, gain = [], []
        for k, s in enumerate(shards):
            v, row, view = score(s, net, device)
            values.append(v)
            gain.append(gains(v, row, view))
            print(f"SCORED {k + 1}/{len(shards)} | {len(v):,} plays | "
                  f"{time.monotonic() - start:.0f}s", flush=True)
        masks = choose(values, gain, share)
        for arm in folder:
            chosen = np.concatenate([g[m] for g, m in zip(gain, masks[arm])])
            print(f"{arm}: {len(chosen):,} plays, mean gain {chosen.mean():+.4f}", flush=True)
    else:
        masks = {arm: [None] * len(shards) for arm in folder}
    result = {}
    for arm in folder:
        about = {"arm": arm, "share": share, "weights_sha256": hashlib.sha256(Path(weights).read_bytes()).hexdigest()}
        result[arm] = [write(s, m, folder[arm] / s.path.name, {**about, "source": str(s.path)})
                       for s, m in zip(shards, masks[arm])]
        print(f"READY {arm} | {sum(s.rows for s in result[arm]):,} plays | {folder[arm]}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="folder that holds processed/")
    p.add_argument("--source", type=Path, help="folder with prepared shard_* folders (default: the current V4 ones)")
    p.add_argument("--shards", type=int, default=10)
    p.add_argument("--share", type=float, default=.25)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from loader import PreparedShard, _manifest, open_prepared

    if not 0 < a.share < 1:
        p.error("--share must be between 0 and 1")
    if a.source:
        paths = [a.source / f"shard_{i:05d}" for i in range(a.shards)]
        shards = [PreparedShard(q, _manifest(q)["rows"]) for q in paths]
    else:
        from v4_targets import _load_ready
        shards = [_load_ready(open_prepared("gc", i, a.data)) for i in range(a.shards)]
    free, need = shutil.disk_usage(a.data).free, sum(s.rows for s in shards) * a.share * 2 * 600
    if free < 1.2 * need:
        sys.exit(f"STOPPED: needs {need / 1e9:.0f} GB, {free / 1e9:.0f} GB free")
    pick(shards, a.data / "processed", a.share, a.device)


if __name__ == "__main__":
    main()
