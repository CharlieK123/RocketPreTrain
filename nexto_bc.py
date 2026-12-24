"""Exact-label Nexto imitation baseline. No replay data or IDM required."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DIMS = (26, 22, 9, 7, 170)
N_ACTIONS = 90
TICKS = 8
FPS = 15
FIELDS = ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")
AGENTS = ("blue-0", "orange-0")
REQUIRED = ("agent.py", "encoder.py", "nexto_obs.py", "nexto-model.pt")


def find_nexto(path):
    candidates = [Path(path)] if path else [
        ROOT / ".local/nexto", ROOT / "nexto",
        Path.home() / "rl_Bot/RLbot/nexto",
        Path.home() / "RocketIDM/.local/nexto",
        Path.home() / "RocketIDM/RocketIDM/.local/nexto",
    ]
    for p in candidates:
        p = p.expanduser().resolve()
        if p.name == "nexto" and all((p / f).is_file() for f in REQUIRED):
            return p
    raise FileNotFoundError(
        "Supply --nexto-dir to your working RLGym v2 nexto package "
        "(agent.py, encoder.py, nexto_obs.py, nexto-model.pt). "
        "The stock RLBot package alone is not sufficient."
    )


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Teacher:
    """Same inference interface as RocketIDM/simulation.py; no exploration."""
    def __init__(self, package):
        sys.path.insert(0, str(package.parent))
        from nexto.agent import Agent
        from nexto.encoder import encode_state_v2
        from nexto.nexto_obs import NextoObsBuilder

        self.actor = Agent().actor.cpu().eval()
        self.table = np.asarray(Agent.make_lookup_table(), dtype=np.float32)
        if self.table.shape != (N_ACTIONS, 8) or len(np.unique(self.table, axis=0)) != N_ACTIONS:
            raise ValueError(f"Unexpected Nexto table: {self.table.shape}")
        if not np.isfinite(self.table).all() or np.abs(self.table).max() > 1:
            raise ValueError("Invalid Nexto controls")
        self.encode = encode_state_v2
        self.obs = NextoObsBuilder(tick_skip=TICKS)

    @torch.inference_mode()
    def decide(self, state, previous, beta=1.0):
        if tuple(state.cars) != AGENTS:
            raise RuntimeError(f"Unexpected Nexto agent ordering: {tuple(state.cars)}")
        observations = self.obs.batched_build_obs(self.encode(state)[None])
        self.obs.add_actions(observations, previous)
        batch = tuple(torch.from_numpy(np.concatenate(x, axis=0)).float()
                      for x in zip(*observations, strict=True))
        logits, _ = self.actor(batch)
        logits = logits.reshape(2, N_ACTIONS)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite Nexto logits")
        if beta == 1.0:
            return logits.argmax(-1).numpy()
        scale = np.log((1 + beta) / (1 - beta)) / np.log(3)
        return torch.distributions.Categorical(logits=logits * scale).sample().numpy()


def verify_applied_controls(car_states, controls):
    """RocketSim skips last_controls updates while a car is demolished."""
    live = np.asarray([not c.is_demoed for c in car_states], dtype=bool)
    applied = np.asarray([[getattr(c.last_controls, f) for f in FIELDS]
                          for c in car_states], np.float32)
    np.testing.assert_array_equal(applied[live], controls[live])
    return int((~live).sum())


class Match:
    """Shared collector/viewer simulation, including matching scoreboard logic."""
    def __init__(self):
        from rlgym.rocket_league.sim import RocketSimEngine
        from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator
        from model.observation import ObservationBuilder, MatchContext

        self.engine = RocketSimEngine(rlbot_delay=False)
        self.team_mutator = FixedTeamSizeMutator(1, 1)
        self.kickoff_mutator = KickoffMutator()
        self.builder = ObservationBuilder()
        self.context = MatchContext
        if self.builder.obj_lengths != DIMS:
            raise ValueError("Observation schema changed")
        # Same pad-index reconciliation as RocketBC/play_pretrain.py.
        try:
            pads = self.engine._arena.get_boost_pads()
            xy = np.asarray([p.get_pos().as_tuple()[:2] for p in pads], np.float32)
        except AttributeError:
            from rlgym.rocket_league.common_values import BOOST_LOCATIONS
            xy = np.asarray(BOOST_LOCATIONS, np.float32)[:, :2]
        if xy.shape != (34, 2):
            raise RuntimeError("Expected 34 boost pads")
        dist = np.linalg.norm(self.builder.pad_xy[:, None] - xy[None], axis=-1)
        order = dist.argmin(axis=1)
        if len(np.unique(order)) != 34 or dist[np.arange(34), order].max() > 2.01:
            raise RuntimeError("Cannot map live boost pad timers")
        self.builder._sim_pad_order = order

    def new_game(self):
        self.scores = [0, 0]
        self.remaining = 300.
        self.overtime = False
        self.done = False
        self.game_steps = 0
        self.reset_kickoff()

    def reset_kickoff(self):
        state = self.engine.create_base_state()
        self.team_mutator.apply(state, {})
        self.kickoff_mutator.apply(state, {})
        self.state = self.engine.set_state(state, {})
        if tuple(self.state.cars) != AGENTS:
            raise RuntimeError(f"Unexpected car order: {tuple(self.state.cars)}")
        self.previous = np.zeros((2, 8), np.float32)
        self.hit = False

    def observation(self):
        kickoff = not self.hit and np.linalg.norm(self.state.ball.position[:2]) < 20
        context = self.context(self.remaining, self.overtime, self.hit,
                               *self.scores, kickoff)
        obs = np.stack([self.builder.flatten(self.builder.from_sim(a, self.state, context))
                        for a in AGENTS]).astype(np.float32, copy=False)
        if obs.shape != (2, sum(DIMS)) or not np.isfinite(obs).all():
            raise RuntimeError("Invalid live observations")
        return obs

    def step(self, controls, audit=False):
        tick = self.state.tick_count
        start_live = np.asarray([not self.state.cars[a].is_demoed for a in AGENTS], dtype=bool)
        self.audit_demo_ticks = 0
        # Exact selected controls applied for each of the eight physics ticks.
        if audit:
            for _ in range(TICKS):
                self.state = self.engine.step(dict(zip(AGENTS, controls[:, None, :])), {})
                states = [self.engine._cars[a].get_state() for a in AGENTS]
                self.audit_demo_ticks += verify_applied_controls(states, controls)
        else:
            repeated = np.repeat(controls[:, None, :], TICKS, axis=1)
            self.state = self.engine.step(dict(zip(AGENTS, repeated)), {})
        if self.state.tick_count != tick + TICKS:
            raise RuntimeError("Incorrect simulation tick skip")
        # Capture before kickoff resets. Exclude self-demo/respawn intervals from BC;
        # the opponent's valid perspective remains eligible.
        end_live = np.asarray([not self.state.cars[a].is_demoed for a in AGENTS], dtype=bool)
        valid_rows = start_live & end_live
        self.previous = controls.copy()
        self.hit |= any(c.ball_touches > 0 for c in self.state.cars.values())
        self.game_steps += 1
        if self.hit and not self.overtime:
            self.remaining = max(0., self.remaining - 1 / FPS)
        goal = bool(self.state.goal_scored)
        was_overtime = self.overtime
        if goal:
            self.scores[self.state.scoring_team] += 1
        if self.remaining <= 0 and not self.overtime:
            self.done = self.scores[0] != self.scores[1]
            self.overtime = not self.done
        if goal and was_overtime:
            self.done = True
        # Bound stalled games and unusually long overtime.
        self.done |= self.game_steps >= 600 * FPS
        if goal and not self.done:
            self.reset_kickoff()
        return valid_rows

    def close(self):
        self.engine.close()


def atomic_json(path, value):
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def collection_signature(package, beta):
    return {
        "schema": 2, "dims": list(DIMS), "tick_skip": TICKS,
        "teacher": {f: digest(package / f) for f in REQUIRED},
        "source": {f: digest(ROOT / f) for f in (
            "nexto_bc.py", "model/observation.py", "bc_loader.py")},
        "beta": beta, "label": "executed_nexto_index_live_start_end", "precision": "float16",
    }


def collect_part(job, stop=None):
    package, root, split, index, rows, seed, beta = job
    torch.set_num_threads(1)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    path = root / split / f"part_{index:04d}"
    path.mkdir(parents=True, exist_ok=True)
    complete = path / "complete.json"
    if complete.exists():
        info = json.loads(complete.read_text())
        if info["rows"] != rows or info["seed"] != seed:
            raise RuntimeError(f"Cached part differs: {path}")
        check_part(path, rows)
        return split, index, rows
    teacher = Teacher(package)
    match = Match()
    i = 0
    try:
        x = np.lib.format.open_memmap(path / "obs.npy", mode="w+", dtype=np.float16,
                                     shape=(rows, sum(DIMS)))
        y = np.lib.format.open_memmap(path / "actions.npy", mode="w+", dtype=np.uint8,
                                     shape=(rows,))
        game = 0
        audit_count = 0
        excluded = 0
        audit_demo_ticks = 0
        decisions = 0
        next_report = 50_000
        counts = np.zeros(N_ACTIONS, dtype=np.int64)
        match.new_game()
        while i < rows:
            if stop is not None and decisions % 256 == 0 and stop.is_set():
                raise InterruptedError('Collection cancelled after another worker failed')
            if match.done:
                game += 1
                match.new_game()
            # Both observations AND both teacher decisions refer to the same t.
            obs = match.observation()
            ids = teacher.decide(match.state, match.previous, beta)
            audit = decisions % 1024 == 0
            valid = match.step(teacher.table[ids], audit=audit)
            audit_count += int(audit)
            audit_demo_ticks += match.audit_demo_ticks
            excluded += int((~valid).sum())
            decisions += 1
            # Preserve live opponents' data even when the other player is demoed.
            keep = np.flatnonzero(valid)[:rows-i]
            n = len(keep)
            x[i:i+n] = obs[keep]
            y[i:i+n] = ids[keep]
            np.add.at(counts, ids[keep], 1)
            i += n
            if i >= next_report or i == rows:
                print(f"{split}/{index:04d}: {i:,}/{rows:,} | "
                      f"demo excluded {excluded:,} | audited demo ticks {audit_demo_ticks:,}", flush=True)
                next_report += 50_000
        x.flush()
        y.flush()
        del x, y
        atomic_json(complete, {"rows": rows, "seed": seed, "games_started": game + 1,
                               "audited_intervals": audit_count, "audited_demo_car_ticks": audit_demo_ticks,
                               "demo_rows_excluded": excluded, "counts": counts.tolist()})
        return split, index, rows
    except Exception as exc:
        raise RuntimeError(f'{split}/{index:04d} failed at row {i:,}, seed {seed}') from exc
    finally:
        match.close()


def check_part(path, rows):
    x = np.load(path / "obs.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(path / "actions.npy", mmap_mode="r", allow_pickle=False)
    if x.shape != (rows, sum(DIMS)) or x.dtype != np.float16 or y.shape != (rows,) or y.dtype != np.uint8:
        raise RuntimeError(f"Invalid part arrays: {path}")
    if y.max() >= N_ACTIONS:
        raise RuntimeError(f"Out of range action ID: {path}")
    return x, y


def collect(args):
    package = find_nexto(args.nexto_dir)
    root = args.data.resolve()
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    teacher = Teacher(package)
    # Smoke test the real teacher, builder, sim and exact control application
    # before launching workers or preparing gigabytes of observations.
    match = Match()
    try:
        match.new_game()
        match.observation()
        ids = teacher.decide(match.state, match.previous)
        match.step(teacher.table[ids], audit=True)
        match.observation()
        # Force a demolished-car case in the actual installed simulator before
        # launching expensive workers. Discard this preflight state afterwards.
        match.new_game()
        match.state.cars[AGENTS[1]].demo_respawn_timer = 1.0
        match.state = match.engine.set_state(match.state, {})
        if not match.state.cars[AGENTS[1]].is_demoed:
            raise RuntimeError("Forced demolition preflight did not produce a demoed car")
        valid = match.step(teacher.table[ids], audit=True)
        if valid[1] or match.audit_demo_ticks != TICKS:
            raise RuntimeError("Demolition preflight did not exclude the demoed car")
        print("Preflight passed: live controls, demo audit, and 8-tick stepping.", flush=True)
    finally:
        match.close()
    signature = collection_signature(package, args.beta)
    signature.update({"train_rows": args.samples, "validation_rows": args.val_samples,
                      "part_rows": args.part_rows, "seed": args.seed})
    manifest = root / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            raise RuntimeError("Dataset configuration differs. Choose a new --data directory.")
        np.testing.assert_array_equal(np.load(root / "action_table.npy"), teacher.table)
    else:
        np.save(root / "action_table.npy", teacher.table)
        atomic_json(manifest, signature)
    jobs = []
    for split, total, offset in (("train", args.samples, 0), ("validation", args.val_samples, 1_000_000)):
        for idx, start in enumerate(range(0, total, args.part_rows)):
            jobs.append((package, root, split, idx, min(total-start, args.part_rows),
                         args.seed + offset + idx, args.beta))
    print(f"Collecting {args.samples:,} train + {args.val_samples:,} validation rows "
          f"| {args.workers} workers | {len(jobs)} parts", flush=True)
    started = time.monotonic()
    completed = 0
    def ready(result):
        nonlocal completed
        split, idx, rows = result
        completed += rows
        print(f"Ready {split}/{idx:04d} | {completed:,} / {args.samples+args.val_samples:,} "
              f"| {time.monotonic()-started:.0f}s", flush=True)

    if args.workers == 1:
        # No child process: errors surface directly, ideal for debugging.
        for job in jobs:
            ready(collect_part(job))
    else:
        # Spawn isolates RocketSim and PyTorch state on Windows and Linux.
        # Stop all active collectors promptly on failure, not after the queue drains.
        ctx = mp.get_context("spawn")
        with ctx.Manager() as manager:
            stop = manager.Event()
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
                futures = {pool.submit(collect_part, j, stop): j for j in jobs}
                try:
                    for future in as_completed(futures):
                        ready(future.result())
                except BaseException:
                    stop.set()
                    print("COLLECTION FAILED — original traceback:", file=sys.stderr, flush=True)
                    traceback.print_exc()
                    for future in futures:
                        future.cancel()
                    raise
    print("Collection complete.", flush=True)


def parts(root, split, manifest):
    total = manifest["train_rows" if split == "train" else "validation_rows"]
    size = manifest["part_rows"]
    out = []
    for i, start in enumerate(range(0, total, size)):
        path = root / split / f"part_{i:04d}"
        rows = min(size, total-start)
        info = json.loads((path / "complete.json").read_text())
        if info["rows"] != rows:
            raise RuntimeError(f"Invalid part metadata: {path}")
        out.append(check_part(path, rows))
    return out


def batches(arrays, batch_size, shuffle, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(arrays)) if shuffle else range(len(arrays))
    for i in order:
        x, y = arrays[i]
        indices = rng.permutation(len(y)) if shuffle else None
        for start in range(0, len(y), batch_size):
            sel = indices[start:start+batch_size] if shuffle else slice(start, start+batch_size)
            yield np.array(x[sel], copy=True), np.array(y[sel], copy=True)


def train(args):
    from main import Model
    root = args.data.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["source"]["model/observation.py"] != digest(ROOT / "model/observation.py"):
        raise RuntimeError("Observation builder changed since collection")
    train_parts = parts(root, "train", manifest)
    val_parts = parts(root, "validation", manifest)
    table = np.load(root / "action_table.npy", allow_pickle=False)
    if table.shape != (N_ACTIONS, 8):
        raise RuntimeError("Invalid action table")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    model = Model(action_space=N_ACTIONS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, eps=1e-5, weight_decay=.01,
                            fused=device.type == "cuda")
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f).exists() for f in ["best.pt", "history.json", "epoch_001.pt"]):
        raise FileExistsError("Training output already exists; choose a different --output")
    table_tensor = torch.tensor(table, device=device)
    history = []
    best = float("inf")

    def run(split_parts, epoch, learning):
        model.train(learning)
        stats = torch.zeros(4 + 8, device=device, dtype=torch.float64)
        total = 0
        started = time.monotonic()
        for step, (x, y) in enumerate(batches(split_parts, args.batch_size, learning,
                                               args.seed+epoch), 1):
            x = torch.from_numpy(x).to(device=device, dtype=torch.float32)
            y = torch.from_numpy(y).to(device=device, dtype=torch.long)
            if learning:
                opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(learning):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                    logits = model(*x.split(DIMS, -1)).float()
                loss = F.cross_entropy(logits, y)
                if learning:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            with torch.no_grad():
                pred = logits.argmax(-1)
                n = len(y)
                stats[0] += loss.detach() * n
                stats[1] += (pred == y).sum()
                stats[2] += (logits.topk(5, -1).indices == y[:, None]).any(-1).sum()
                stats[3] += (table_tensor[pred] == table_tensor[y]).all(-1).sum()
                stats[4:] += (table_tensor[pred] == table_tensor[y]).sum(0)
                total += n
            if learning and step % 100 == 0:
                s = stats[:2].cpu().numpy() / total
                print(f"Epoch {epoch} | Step {step:,} | Loss {s[0]:.4f} | Acc {s[1]:.2%} "
                      f"| {total/(time.monotonic()-started):,.0f} samples/s", flush=True)
        s = stats.cpu().numpy() / total
        return {"loss": float(s[0]), "top1": float(s[1]), "top5": float(s[2]),
                "control_match": float(s[3]), "axis_accuracy": dict(zip(FIELDS, s[4:].tolist())),
                "rows": total}

    print(f"Model {sum(p.numel() for p in model.parameters()):,} params | {device} | BF16 {bf16}", flush=True)
    for epoch in range(1, args.epochs+1):
        training = run(train_parts, epoch, True)
        validation = run(val_parts, epoch, False)
        record = {"epoch": epoch, "train": training, "validation": validation}
        history.append(record)
        print(json.dumps(record), flush=True)
        saved = {"epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
                 "action_space": N_ACTIONS, "action_table": torch.from_numpy(table),
                 "obs_dims": DIMS, "collection": manifest, "validation": validation}
        path = output / f"epoch_{epoch:03d}.pt"
        torch.save(saved, path.with_suffix(".pt.part"))
        path.with_suffix(".pt.part").replace(path)
        if validation["loss"] < best:
            best = validation["loss"]
            # Best inference checkpoint; full optimizer remains in epoch files.
            torch.save({k: v for k, v in saved.items() if k != "optimizer"}, output / "best.pt.part")
            (output / "best.pt.part").replace(output / "best.pt")
        atomic_json(output / "history.json", history)
    print(f"Best checkpoint: {output / 'best.pt'}")


@torch.inference_mode()
def play(args):
    from main import Model
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["action_space"] != N_ACTIONS or tuple(saved["obs_dims"]) != DIMS:
        raise RuntimeError("Not a Nexto BC checkpoint")
    if saved["collection"]["source"]["model/observation.py"] != digest(ROOT / "model/observation.py"):
        raise RuntimeError("Checkpoint observation builder differs from current source")
    table = saved["action_table"].numpy()
    model = Model(action_space=N_ACTIONS).to(device).eval()
    model.load_state_dict(saved["model"], strict=True)
    teacher = None if args.self_play else Teacher(find_nexto(args.nexto_dir))
    if teacher is not None:
        np.testing.assert_array_equal(table, teacher.table)
    renderer = None
    if not args.headless:
        if args.rlviser_dir:
            os.chdir(args.rlviser_dir.resolve())
        from rlgym.rocket_league.rlviser import RLViserRenderer
        renderer = RLViserRenderer(tick_rate=FPS)
    match = Match()
    try:
        match.new_game()
        steps = 0
        print(f"Student vs {'student' if teacher is None else 'Nexto'} | "
              f"{'greedy' if not args.sample else 'sampled'} | {FPS} Hz")
        while not args.steps or steps < args.steps:
            start = time.monotonic()
            if renderer is not None:
                renderer.render(match.state, {})
            obs = torch.from_numpy(match.observation()).to(device)
            logits = model(*obs.split(DIMS, -1)).float()
            ids = (torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
                   if args.sample else logits.argmax(-1)).cpu().numpy()
            if teacher is not None:
                other = 1 if args.student_team == "blue" else 0
                ids[other] = teacher.decide(match.state, match.previous)[other]
            match.step(table[ids])
            steps += 1
            if match.done:
                print(f"Final {match.scores} | {match.game_steps} steps", flush=True)
                match.new_game()
            if renderer is not None:
                time.sleep(max(0., 1 / FPS - (time.monotonic()-start)))
    except KeyboardInterrupt:
        pass
    finally:
        if renderer is not None:
            renderer.close()
        match.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--nexto-dir")
    c.add_argument("--data", type=Path, default=ROOT / "data/nexto_exact")
    c.add_argument("--samples", type=int, default=5_000_000)
    c.add_argument("--val-samples", type=int, default=250_000)
    c.add_argument("--part-rows", type=int, default=250_000)
    c.add_argument("--beta", type=float, default=0.95, help="Nexto sampling beta; 1 means greedy")
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--seed", type=int, default=123)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, default=ROOT / "data/nexto_exact")
    t.add_argument("--output", type=Path, default=ROOT / "checkpoints/nexto_exact")
    t.add_argument("--epochs", type=int, default=7)
    t.add_argument("--batch-size", type=int, default=2048)
    t.add_argument("--seed", type=int, default=123)
    t.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    v = sub.add_parser("play")
    v.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/nexto_exact/best.pt")
    v.add_argument("--nexto-dir")
    v.add_argument("--self-play", action="store_true")
    v.add_argument("--student-team", choices=("blue", "orange"), default="blue")
    v.add_argument("--sample", action="store_true")
    v.add_argument("--seed", type=int, default=123)
    v.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    v.add_argument("--rlviser-dir", type=Path, default=Path.home() / "rocket_league_BC/RocketBC")
    v.add_argument("--headless", action="store_true")
    v.add_argument("--steps", type=int, default=0)
    args = p.parse_args()
    if args.command == "collect":
        if any(n <= 0 or n % 2 for n in (args.samples, args.val_samples, args.part_rows)):
            p.error("Sample counts and part size must be positive even numbers")
        if not 0 < args.beta <= 1:
            p.error("Beta must be in (0, 1]")
        if args.workers < 1 or not 0 <= args.seed < 2**32-2_000_000:
            p.error("Invalid workers or seed")
        collect(args)
    elif args.command == "train":
        if args.epochs < 1 or args.batch_size < 1:
            p.error("Epochs and batch size must be positive")
        train(args)
    else:
        if args.steps < 0:
            p.error("Steps must be nonnegative")
        play(args)


if __name__ == "__main__":
    main()
