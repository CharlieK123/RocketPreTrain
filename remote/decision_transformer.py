"""A Decision Transformer that copies people, and its twin without a history, against the best bot of job 007.

Both learn from every play of the ten shards. As in a Decision Transformer, each play comes with how well it turned
out, and in matches the bot asks for a good one. The number is the rank of the play's gain among plays from as good a
position (every_play.how_good). The paper uses the goals still to come, which mostly says who was winning anyway.
"Decision transformer" also looks back at the last rows of the game (model/history.py): where the ball and the other
car have been on the field. It doesn't see its own last inputs, nor its own car's past, which gives them away. A small
copy with them, as in the paper, went on doing whatever it did last and lost 57-177.
"Decision twin" is the same network without that history, trained on the same batches. What it loses by is what the
history is worth. Both are told the two plans of more_shards.py.

How well a play turned out and the plans come from later rows. They are told in training only. In matches the bot always
hears .75, and two small networks guess the plans from the row at hand.

First it writes all plays of the ten shards in time order, 1 GB a shard, which more_shards.py can use too. Then it
measures how fast it trains and makes as many passes as fit in MINUTES, at most PASSES. Existing files are only read.
Safe to run again: finished shards and checkpoints are reused. Needs the finished job 007 (clean_shards.py).
"""
import argparse
import copy
import itertools
import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import clean_shards as C

BOT, TWIN = "decision transformer", "decision twin"  # clean_shards.open_bot tells names with "decision" the plans and .75
OLD, NEXTO = "no spin on time", "Nexto bot"
PASSES, MINUTES = 4, 25  # over all plays, for each of the two
BACK, PIECE = 16, 32  # rows it looks back in each of two blocks, 2 seconds in all, and rows of a game that are trained together
AT_ONCE = 3  # shards whose plays are shuffled together
GB, RESERVE = 1.1, 8  # a shard's plays, and what stays free
MATCHES = (((OLD, BOT), (C.STEADY, C.SHARP)),
           ((TWIN, BOT), (C.STEADY, C.SHARP)),
           ((OLD, TWIN), (C.STEADY,)),
           ((NEXTO, BOT), (C.STEADY,)))


def in_order(row, view, starts):
    """The rows of a shard in the order they were played, and for each a number that is new after every gap."""
    order = np.lexsort((row, view))
    r, p, game = row[order], view[order], np.searchsorted(starts, row[order], "right")
    new = np.r_[True, (np.diff(r) != 1) | (np.diff(p.astype(int)) != 0) | (np.diff(game) != 0)]
    return order, np.cumsum(new) - 1


def cut(stretch, piece, rng):
    """Row numbers [pieces, piece]: the stretches in random order, one after another, cut into pieces. A few rows are left over."""
    first = np.flatnonzero(np.r_[True, np.diff(stretch) != 0])
    length = np.diff(np.r_[first, len(stretch)])
    k = rng.permutation(len(first))
    first, length = first[k], length[k]
    rows = np.repeat(first - np.r_[0, np.cumsum(length)[:-1]], length) + np.arange(len(stretch))
    rows = rows[rng.integers(min(piece, len(rows) - piece + 1)):]
    rows = rows[:len(rows) // piece * piece].reshape(-1, piece)
    return rows[rng.permutation(len(rows))]


class Games:
    """All plays of some shards as training batches for Optimise, in pieces of games. A stretch of play is shown in the
    mirror as a whole or not at all. history: whether the batches say which rows belong together, for model/history.py.
    most: this many batches a pass at most."""

    def __init__(self, folders, history=True, size=2048, piece=PIECE, device="cuda", seed=67, most=None):
        from bc_loader import PAD_XY, load_action_table
        from loader import _signature
        from model.mirror import Mirror

        self.folders, self.history, self.size, self.piece = folders, history, size, piece
        self.device, self.seed, self.most = device, seed, most
        self.mirror = Mirror(load_action_table(), PAD_XY, device)
        about = [json.loads((f / "manifest.json").read_text()) for f in folders]
        if any(a["signature"] != _signature() for a in about):
            raise ValueError("Some plays were kept with other inputs or moves")
        self.starts = [np.array([game["start"] for game in a["replays"]]) for a in about]
        self.rows, self.shards = sum(a["rows"] for a in about), len(folders)

    def read(self, k):
        """A shard's plays in time order: inputs, moves, odds, tank, span, how good, stretch."""
        import torch
        import touch
        from every_play import FILES

        row, view, plans, good, *big = (np.load(self.folders[k] / f"{name}.npy")
                                        for name in ("row", "perspective", "plans", "how_good", *FILES))
        order, stretch = in_order(row, view, self.starts[k])
        parts = *(v[order] for v in big), plans[order, 0], touch.spans(plans[order, 1]), good[order], stretch
        return [torch.from_numpy(np.ascontiguousarray(v)).to(self.device) for v in parts], stretch

    def __call__(self, epoch):
        return itertools.islice(self.all(epoch), self.most)

    def all(self, epoch):
        import torch

        rng = np.random.default_rng([self.seed, epoch])
        order = rng.permutation(len(self.folders))
        for at in range(0, len(order), AT_ONCE):
            shards = [self.read(k) for k in order[at:at + AT_ONCE]]
            pieces = [cut(stretch, self.piece, rng) for _, stretch in shards]
            which = np.concatenate([np.full(len(p), k) for k, p in enumerate(pieces)])
            pieces = np.concatenate(pieces)
            flips = [torch.from_numpy(rng.random(stretch[-1] + 1) < .5).to(self.device) for _, stretch in shards]
            shuffled = rng.permutation(len(pieces))
            for some in np.split(shuffled, range(self.size // self.piece, len(shuffled), self.size // self.piece)):
                some = some[np.argsort(which[some], kind="stable")]
                parts = []
                for k in np.unique(which[some]):
                    n = torch.from_numpy(pieces[some[which[some] == k]].ravel()).to(self.device)
                    values = [v[n] for v in shards[k][0]]
                    parts.append([*values, flips[k][values[-1]]])
                yield self.batch(*(torch.cat(v) for v in zip(*parts)))
            del shards

    def batch(self, inputs, moves, odds, tank, span, good, stretch, flip):
        import torch
        from every_play import tell, unfold
        from loader import OBJ_LENGTHS

        objects = tell(unfold(inputs.float()), tank, span, good.float()).split(OBJ_LENGTHS, 1)
        moves, odds, flip = moves.long(), odds.float(), flip[:, None]
        odds = odds / odds.sum(1, keepdim=True)
        there = odds * self.mirror.has_image[moves]
        total = there.sum(1, keepdim=True)
        there = torch.where(total > self.mirror.least, there / total.clamp_min(1e-9), 0)  # a move without mirror image teaches nothing
        objects = [torch.where(flip, m, x) for m, x in zip(self.mirror.image(objects), objects)]
        moves, odds = torch.where(flip, self.mirror.move[moves], moves), torch.where(flip, there, odds)
        if self.history:
            objects.append(stretch.view(-1, self.piece))
        return SimpleNamespace(objects=objects, top1=moves.gather(1, odds.argmax(1, keepdim=True))[:, 0], topk_ids=moves,
                               soft_target_probs=odds)


def network(batches):
    """The network for these batches, its inputs scaled to some of their rows."""
    import torch
    from model.history import History
    from model.light import Light

    rows = torch.cat([torch.cat(tuple(b.objects[:5]), 1).cpu() for b in itertools.islice(batches(0), 16)])
    return (History(back=BACK) if batches.history else Light(unseen=())).scale_to(rows)


def seconds_a_pass(batches, model, device, steps):
    """How long a pass over these batches takes with this model, which is not worth keeping afterwards."""
    import torch

    model, table = model.to(device).train(), batches(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

    def run(count):
        for batch in itertools.islice(table, count):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):  # not every processor can do it
                logits = model(*batch.objects)
            (-(batch.soft_target_probs * logits.float().log_softmax(1).gather(1, batch.topk_ids)).sum(1).mean()).backward()
            optimizer.step()
        return float(logits.detach().float().mean())  # waits for the GPU

    start = time.monotonic()
    first = next(iter(table))
    reading = time.monotonic() - start
    run(max(1, steps // 10))
    start = time.monotonic()
    run(steps)
    a_step = (time.monotonic() - start) / steps
    print(f"  {len(first.top1) / a_step:,.0f} rows a second", flush=True)
    return a_step * batches.rows / len(first.top1) + reading * len(batches.folders) / min(AT_ONCE, len(batches.folders))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=int, default=C.SHARDS)
    p.add_argument("--passes", type=int, default=PASSES)
    p.add_argument("--minutes", type=float, default=MINUTES, help="For each training")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--batches", type=int, help="Shorter passes, for testing only")
    p.add_argument("--reserve", type=float, default=RESERVE, help="GB of the disk that stay free")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    import compare_bots
    import more_shards as M
    from loader import open_prepared
    from model.train import Optimise
    from pick_plays import Value
    from retrain_v4 import find_data, smoke_test

    begun = time.monotonic()
    C.stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    data = find_data()
    home, indices = data.parent, range(args.shards)
    source = sorted((data / "processed").glob("best-plays-v2-lead*/gc"))
    old = max(home.glob(f"checkpoint_v4_no-spin-on-time_*-mean_{C.PASSES}.pt"), default=None)
    nexto = next((r / "checkpoints/nexto_exact/epoch_001.pt" for r in (Path.cwd(), home)
                  if (r / "checkpoints/nexto_exact/epoch_001.pt").is_file()), None)
    if len(source) != 1 or not all((old, nexto)):
        C.stop("this needs the finished job 007-human-copies.")
    lead = int(source[0].parent.name[-1])  # a label comes from lead - 1 rows later
    folder = data / f"processed/every-play-v2-lead{lead}/gc"
    missing = [i for i in indices if not (folder / f"shard_{i:05d}").exists()]
    free, need = shutil.disk_usage(data).free / 1e9, len(missing) * GB + 1
    print(f"It trains two bots on {args.shards} shards, at most {args.minutes:g} minutes each, and plays "
          f"{sum(len(ways) for _, ways in MATCHES)} matches of {args.games} games. "
          f"With 15 to 20 minutes for the plays that should take about an hour and a half.\n"
          f"It writes {need:.0f} GB next to the shards and deletes nothing. {free:.0f} GB of the disk are free.", flush=True)
    if free < need + args.reserve:
        C.stop(f"it needs {need + args.reserve:.0f} GB of free disk space.")

    C.stage(f"Keeping all plays in time order ({len(missing)} of {args.shards} shards to do)")
    start = time.monotonic()
    if missing:
        with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
            judge = Value.load().to(args.device)
            for k, i in enumerate(missing, 1):
                M.keep_plays(pool, judge, data, open_prepared("gc", i, data), i, folder, lead, args.device)
                left = (time.monotonic() - start) / k * (len(missing) - k) / 60
                print(f"  Shard {i:05d} done | {k}/{len(missing)} | {C.minutes(start)}, about {left:.0f} left", flush=True)
    games = {name: Games([folder / f"shard_{i:05d}" for i in indices], name == BOT, device=args.device, most=args.batches)
             for name in (BOT, TWIN)}

    def path(name, passes):
        return home / f"checkpoint_v4_{name.replace(' ', '-')}_{args.shards}-lead{lead}-back{BACK}-mean_{passes}.pt"

    passes = next((n for n in range(args.passes, 0, -1) if path(BOT, n).exists() and path(TWIN, n).exists()), 0)
    if not passes:
        C.stage("How fast it trains")
        a_pass = 0
        for batches in games.values():
            model = network(batches)
            smoke_test(batches, args.device, C.AVERAGE, make=lambda: copy.deepcopy(model))
            a_pass = max(a_pass, seconds_a_pass(batches, model, args.device, 300 if args.device == "cuda" else 3))
        passes = max(1, min(args.passes, int(args.minutes * 60 / a_pass)))
        print(f"A pass over {games[BOT].rows:,} rows takes about {a_pass / 60:.1f} minutes, so each bot gets {passes}.", flush=True)

    bots, summary = {OLD: old, NEXTO: nexto}, []
    for name, batches in games.items():
        bots[name] = path(name, passes)
        if not bots[name].exists():
            for n in range(1, passes):  # left by a run that was stopped halfway
                path(name, n).unlink(missing_ok=True)
            C.stage(f"Training: {name}, {batches.rows:,} rows, {passes} passes")
            torch.manual_seed(67)
            start = time.monotonic()
            Optimise(epochs=passes, minibatch_size=batches.size, shards=batches, model=network(batches), device=args.device, log_every=2000,
                     checkpoint_prefix=str(bots[name]).removesuffix(f"_{passes}.pt"), label_version="v2", average=C.AVERAGE)
            print(f"Took {C.minutes(start)}. Saved next to the data folder.", flush=True)
        C.stage("Matches")
        if args.device == "cuda":
            torch.cuda.empty_cache()  # the processes that play need the room
        now = [(a + how, b + how) for (a, b), ways in MATCHES for how in ways if name in (a, b) and {a, b} <= bots.keys()]
        summary += C.play_all(now, bots, args.device, args.games, args.steps or compare_bots.STEPS, args.workers)
        C.stage("Summary")
        print("\n".join(summary), flush=True)
    print(f"\nAll of it took {C.minutes(begun)}.")


if __name__ == "__main__":
    main()
