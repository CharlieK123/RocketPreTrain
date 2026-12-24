"""Two new bots from the same ten shards: V4 labels on time-repaired rows, then Nexto's choice on those rows.

Reads the rows, order and V4 labels prepared for checkpoint_v4_orientfix_1.pt. The first
new bot differs from it only in timing_repair.py, and the second differs from the first
only in its labels. Existing data and checkpoints are only read. Safe to run again:
finished shards and checkpoints are reused.
"""
import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SHARDS = 10
NEXTO_FILES = ("agent.py", "encoder.py", "nexto_obs.py", "nexto-model.pt")


def stage(text):
    print(f"\n=== {text}", flush=True)


def stop(text):
    sys.exit(f"STOPPED: {text}")


def minutes(start):
    return f"{(time.monotonic() - start) / 60:.1f} minutes"


# ---------------------------------------------------------------- Nexto

def find_teacher(folder, wanted):
    """The local nexto package that labelled the exact Nexto data, by the file hashes that run recorded."""
    from nexto_bc import digest

    home = Path.home()
    roots = (Path.cwd(), folder, home / "RocketIDM", home / "RocketIDM/RocketIDM", home / "rl_Bot/RLbot")
    found = {r / sub for r in roots for sub in (".local/nexto", "nexto")}
    skip = {"appdata", "node_modules", ".venv", "venv", ".git", "site-packages", "__pycache__", "$recycle.bin"}

    def complete(paths):
        return sorted((p for p in paths if all((p / f).is_file() for f in NEXTO_FILES)),
                      key=lambda p: -sum(digest(p / f) == wanted[f] for f in NEXTO_FILES))

    def right(p):
        return digest(p / "nexto-model.pt") == wanted["nexto-model.pt"]

    options = complete(found)
    if not options or not right(options[0]):
        print("Looking for the nexto folder...", flush=True)
        deadline = time.monotonic() + 120
        for root, dirs, files in os.walk(home):
            if "nexto-model.pt" in files:
                found.add(Path(root))
            if time.monotonic() > deadline:
                break
            dirs[:] = [d for d in dirs if d.lower() not in skip]
        options = complete(p for p in found if p.name == "nexto")
    if not options or not right(options[0]):
        stop("could not find the Nexto that labelled the exact Nexto data. Nothing was written.")
    changed = [f for f in NEXTO_FILES if digest(options[0] / f) != wanted[f]]
    if changed:  # check_batch still has to pass
        print(f"Same Nexto weights, but edited since: {', '.join(changed)}")
    return options[0].resolve()


def check_batch(teacher, batch, beta, steps=300):
    """The batched Nexto must match nexto_bc.Teacher on live states."""
    import torch
    from nexto_batch import from_state
    from nexto_bc import Match

    torch.manual_seed(0)
    match, worst, differ, same = Match(), 0., np.zeros(24), 0
    try:
        match.new_game()
        for _ in range(steps):
            state, previous = match.state, match.previous
            seen = teacher.obs.batched_build_obs(teacher.encode(state)[None])
            teacher.obs.add_actions(seen, previous)
            q, kv, mask = (torch.from_numpy(np.concatenate(x)).float() for x in zip(*seen))
            live = *from_state(state, match.builder._sim_pad_order), previous[None]
            with torch.inference_mode():
                real = teacher.actor((q, kv, mask))[0].reshape(2, -1)
                network = batch.net(q.to(batch.device), kv.to(batch.device)).cpu()
                worst = max(worst, float((real - network).abs().max()))
                differ = np.maximum(differ, (batch.inputs(*live)[1].cpu() - kv).abs().amax((0, 1)).numpy())
                same += int((batch.logits(*live)[0].cpu().argmax(-1) == real.argmax(-1)).sum())
            match.step(teacher.table[teacher.decide(state, previous, beta)])
            if match.done:
                match.new_game()
    finally:
        match.close()
    print(f"Batched Nexto against the real agent on {2 * steps} live decisions: same best action "
          f"{same / 2 / steps:.1%}, largest score difference {worst:.4f}, "
          f"input columns that differ: {np.flatnonzero(differ > 1e-3).tolist() or 'none'}", flush=True)
    if worst > .05 or same < 2 * steps * .95:
        stop("the batched Nexto does not match the real one. Nothing was written.")


def blank_rows():
    """Unfinished collections leave rows of zeros. The trainer should only ever have read finished parts."""
    for folder in sorted(Path("data").glob("nexto_exact*")):
        for split in ("train", "validation"):
            found = {True: [], False: []}
            for part in sorted((folder / split).glob("part_*")):
                try:
                    x = np.load(part / "obs.npy", mmap_mode="r")[::50]
                    found[(part / "complete.json").is_file()].append(float((x == 0).all(1).mean()))
                except (OSError, ValueError):
                    found[False].append(1.)
            for done, blank in found.items():
                if blank:
                    print(f"  {folder.name}/{split}: {len(blank)} {'finished' if done else 'UNFINISHED'} parts, "
                          f"{np.mean(blank):.1%} blank rows")


# ---------------------------------------------------------------- data

_builder = None


def write_observations(job):
    """Worker: gathered FP16 rows and mechanics to one block of FP16 observations."""
    global _builder
    from bc_loader import make_batch
    from model.observation import ObservationBuilder

    _builder = _builder or ObservationBuilder()
    path, rows, mechanics, view = job
    batch = make_batch(rows, mechanics, None, np.arange(len(rows)), view, None)
    obs = np.concatenate(_builder.from_bc(batch), axis=-1).astype(np.float16)
    if not np.isfinite(obs).all():
        raise ValueError(f"Non-finite observations in {path.name}")
    np.save(path, obs, allow_pickle=False)
    return path.stat().st_size


def replay_jobs(raw, ids, meta, events, size=6):
    """Groups of whole replays for timing_repair.fix_replays."""
    replays = [(r["length"], r.get("car_bodies") or [None, None],
                events[r["ev_start"]:r["ev_start"] + r["ev_length"]]) for r in meta["replays"]]
    start = 0
    for i in range(0, len(replays), size):
        group = replays[i:i + size]
        stop = start + sum(r[0] for r in group)
        yield raw[start:stop], ids[start:stop], group
        start = stop


def travel(rows, meta):
    """5/25/50/75/95th percentile of the ticks each car travels per row. Live play is 8 every time."""
    from timing_repair import CARS, travel_ticks
    out = []
    for r in meta["replays"][:60]:
        a = rows[r["start"]:r["start"] + r["length"]].astype(np.float64)
        for o in CARS:
            ticks, trusted = travel_ticks(a[:, o:o + 26])
            out.append(ticks[trusted])
    return np.percentile(np.concatenate(out), (5, 25, 50, 75, 95))


def nexto_targets(targets, actions, to279):
    """The same rows with Nexto's action as a hard label."""
    y = targets.copy()
    y["top1"] = y["original_top1"] = to279[actions[y["row"], y["perspective"]]]
    y["topk_ids"], y["topk_probs"] = 0, 0
    y["topk_ids"][:, 0], y["topk_probs"][:, 0] = y["top1"], 1
    y["confidence"], y["label_corrected"] = 1, False
    return y


def nexto_actions(batch, rows, mechanics, ids, meta, beta, seed, size=8192):
    """Nexto's action [n,2] for every stored row, with the car's labelled input of the row before as its last action."""
    import torch
    from nexto_batch import from_rows
    from timing_repair import controls
    from bc_loader import load_action_table

    generator = torch.Generator(batch.device).manual_seed(seed)
    previous = np.zeros((len(rows), 2, 8), np.float32)
    previous[1:] = controls(load_action_table(), ids, mechanics[:, [12, 25]])[:-1]
    previous[[r["start"] for r in meta["replays"]]] = 0
    return np.concatenate([
        batch.choose(*from_rows(rows[i:i + size], mechanics[i:i + size]), previous[i:i + size],
                     beta=beta, generator=generator)
        for i in range(0, len(rows), size)]).astype(np.uint8)


def open_arm(folder, i):
    from loader import PreparedShard, _manifest
    path = folder / f"shard_{i:05d}"
    return PreparedShard(path, _manifest(path)["rows"])


def share(source, target):
    """The same file under a second name, or a copy where Windows refuses that."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def build_shard(pool, batch, base, data, i, arms, to279, beta, code):
    """One shard: repaired observations once on disk, with V4 targets in one folder and Nexto's in the other."""
    from bc_loader import decompress, load_events, read_meta, read_targets
    from loader import _manifest, _paths, _publish
    from timing_repair import fix_replays

    states = _paths(data, "gc", i)[0] / f"shard_{i:05d}.zst"
    meta = read_meta(states)
    n = meta["shape"][0]
    raw = np.frombuffer(decompress(states), "<f2").reshape(n, 70)
    y = read_targets(data / "gc/labels_v4" / f"shard_{i:05d}.idm.npz.zst", n)
    ids = np.where(y["valid"][:, None], y["top1"], 65535).astype(np.uint16)
    del y
    jobs = replay_jobs(raw, ids, meta, load_events(states.with_suffix(".events.bin"), meta))
    done = list(pool.map(fix_replays, jobs))
    rows, mechanics = (np.concatenate(x) for x in zip(*done))
    del done
    if i == 0:
        before, after = travel(raw, meta), travel(rows, meta)
        for name, t in (("stored", before), ("repaired", after)):
            print(f"  Ticks each car travels per row, {name:8s}: " + " / ".join(f"{v:.1f}" for v in t))
        known = (mechanics[:, [12, 25]] >= 0).mean()
        print(f"  Handbrake known from the replay's events in {known:.1%} of rows", flush=True)
        if after[3] - after[1] >= before[3] - before[1]:
            stop("the repair did not make the cars' movement more even.")

    blocks = _manifest(base.path)["blocks"]
    scratch = [a.with_name(f"shard_{i:05d}.partial-{uuid.uuid4().hex}") for a in (arms[0] / "x", arms[1] / "x")]
    for s in scratch:
        s.mkdir(parents=True)
    try:
        targets = [np.load(base.targets_path / f"{b['id']:05d}.targets.npy") for b in blocks]
        names = [f"{b['id']:05d}" for b in blocks]
        seen = mechanics.copy()
        seen[:, [12, 25]] = -1  # as build_bc_loader does, so nothing but timing changes
        written = [pool.submit(write_observations, (scratch[0] / f"{name}.obs.npy", rows[t["row"]], seen[t["row"]],
                                                    t["perspective"])) for name, t in zip(names, targets)]
        actions = nexto_actions(batch, rows, mechanics, ids, meta, beta, seed=67 + i)
        sizes = [w.result() for w in written]
        for arm, folder in zip(("v4", "nexto"), scratch):
            listed = []
            for name, t, b, size in zip(names, targets, blocks, sizes):
                if arm == "nexto":
                    share(scratch[0] / f"{name}.obs.npy", folder / f"{name}.obs.npy")
                    t = nexto_targets(t, actions, to279)
                np.save(folder / f"{name}.targets.npy", t, allow_pickle=False)
                listed.append({"id": b["id"], "rows": b["rows"], "obs_bytes": size,
                               "targets_bytes": (folder / f"{name}.targets.npy").stat().st_size})
            m = {**_manifest(base.path), "blocks": listed, "targets": arm, "timing_repair_sha256": code,
                 "nexto_beta": beta if arm == "nexto" else None}
            (folder / "manifest.json").write_text(json.dumps(m, indent=2))
            _manifest(folder)
        for arm, folder in zip(arms, scratch):
            _publish(folder, arm / f"shard_{i:05d}")
    finally:
        for s in scratch:
            shutil.rmtree(s, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=int, default=SHARDS)
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    import compare_bots
    import timing_repair
    from bc_loader import load_action_table
    from check_orientation import check_prepared
    from loader import OBS_DIM, TARGET_DTYPE, open_prepared
    from main import Model
    from model.train import Optimise
    from nexto_batch import BatchTeacher
    from nexto_bc import Teacher
    from retrain_v4 import find_data, smoke_test
    from v4_targets import _load_ready, file_sha

    stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        stop("PyTorch cannot see the GPU.")
    print("GPU:", torch.cuda.get_device_name() if args.device == "cuda" else "none (test run)",
          "| PyTorch", torch.__version__, "|", args.workers, "CPU workers")
    data = find_data()
    folder, indices = data.parent, range(args.shards)
    try:
        bases = [_load_ready(open_prepared("gc", i, data)) for i in indices]
    except FileNotFoundError as e:
        stop(f"the prepared shards of job 003 are missing: {e}")
    today = folder / "checkpoint_v4_orientfix_1.pt"
    exact = next((r / "checkpoints/nexto_exact/epoch_001.pt" for r in (Path.cwd(), folder)
                  if (r / "checkpoints/nexto_exact/epoch_001.pt").is_file()), None)
    if exact is None or not today.is_file():
        stop("a checkpoint to compare with is missing (checkpoint_v4_orientfix_1.pt or nexto_exact/epoch_001.pt).")

    code = file_sha(timing_repair.__file__)
    arms = [data / "processed" / f"timing-{code[:8]}{arm}" / "gc" for arm in ("", "-nexto")]
    missing = [i for i in indices if not all((a / f"shard_{i:05d}").exists() for a in arms)]
    rows = sum(b.rows for b in bases)
    need = sum(bases[i].rows for i in missing) * (2 * OBS_DIM + 2 * TARGET_DTYPE.itemsize) + 2e9
    free = shutil.disk_usage(data).free
    print(f"Training rows: {rows:,}. Free disk space: {free / 1e9:.0f} GB. This needs up to {need / 1e9:.0f} GB.")
    if free < need + 5e9:
        stop("not enough free disk space.")
    print("Exact Nexto data on this PC:")
    blank_rows()

    collection = torch.load(exact, map_location="cpu", weights_only=True)["collection"]
    teacher = Teacher(find_teacher(folder, collection["teacher"]))
    batch, beta = BatchTeacher(teacher, args.device), collection["beta"]
    check_batch(teacher, batch, beta)
    same = (load_action_table()[None] == teacher.table[:, None]).all(-1)
    if not (same.sum(1) == 1).all() or same.sum(0).max() > 1:
        stop("Nexto's 90 actions do not each match one of the 279.")
    to279 = same.argmax(1).astype(np.uint16)

    stage(f"Repairing the timing and asking Nexto ({len(missing)} of {args.shards} shards to do)")
    start = time.monotonic()
    for a in arms:
        for leftover in a.glob("*.partial-*"):  # only one job runs at a time
            shutil.rmtree(leftover, ignore_errors=True)
    if missing:
        # Windows always starts workers this way, so the tests should too.
        with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
            for k, i in enumerate(missing, 1):
                for a in arms:  # one arm finished without the other
                    shutil.rmtree(a / f"shard_{i:05d}", ignore_errors=True)
                build_shard(pool, batch, bases[i], data, i, arms, to279, beta, code)
                left = (time.monotonic() - start) / k * (len(missing) - k) / 60
                print(f"  Shard {i:05d} done | {k}/{len(missing)} | {minutes(start)}, about {left:.0f} left", flush=True)
    shards = [[open_arm(a, i) for i in indices] for a in arms]
    if not check_prepared(sorted(shards[0][0].path.glob("*.obs.npy"))):
        stop("the repaired data did not pass the orientation check.")
    sample = [np.load(s[0].path / "00000.targets.npy", mmap_mode="r")["top1"] for s in shards]
    print(f"Nexto picks V4's top label on {np.mean(sample[0] == sample[1]):.1%} of rows.")

    bots = {"today's V4": today, "repaired V4": folder / "checkpoint_v4_timing_1.pt",
            "Nexto labels": folder / "checkpoint_nexto_on_human_1.pt", "Nexto bot": exact}
    stage("Short training tests")
    for name, arm in zip(("repaired V4", "Nexto labels"), shards):
        if not bots[name].exists():
            smoke_test(arm[0], args.device)
    for name, arm, label in zip(("repaired V4", "Nexto labels"), shards, ("v4", "nexto")):
        path = bots[name]
        if path.exists():
            stage(f"{path.name} already exists, skipping its training")
            continue
        stage(f"Training: {name}, 1 epoch")
        torch.manual_seed(67)  # same first weights and batches as today's V4
        start = time.monotonic()
        Optimise(epochs=1, minibatch_size=2048, shards=arm, model=Model(), device=args.device, log_every=500,
                 checkpoint_prefix=str(path.with_name(path.name.removesuffix("_1.pt"))), label_version=label)
        print(f"Took {minutes(start)}. Saved next to the data folder.", flush=True)

    stage("Matches")
    summary = []
    pairs = [(a, b, False, args.games) for a, b in (
        ("today's V4", "repaired V4"), ("today's V4", "Nexto labels"), ("repaired V4", "Nexto labels"),
        ("Nexto bot", "repaired V4"), ("Nexto bot", "Nexto labels"))]
    pairs += [("today's V4", "repaired V4", True, args.games // 2), ("Nexto bot", "Nexto labels", True, args.games // 2)]
    for a, b, greedy, games in pairs:
        start = time.monotonic()
        style = "always the best move" if greedy else "sampled moves"
        goals, stats = compare_bots.play(*(compare_bots.Bot(bots[x], args.device, greedy) for x in (a, b)), games,
                                         steps=args.steps or compare_bots.STEPS)
        print(f"\n--- {style}", end="")
        compare_bots.report([a, b], goals, stats)
        d = goals[:, 1] - goals[:, 0]
        summary.append(f"{b:12s} v {a:12s} {style:20s} won {(d > 0).sum():2d}, drew {(d == 0).sum():2d}, lost "
                       f"{(d < 0).sum():2d}, goals per game {d.mean():+.2f} (SE {d.std(ddof=1) / games ** .5:.2f})")
        print(f"  ({minutes(start)})", flush=True)
    stage("Summary")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
