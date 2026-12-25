"""Train the best shard bot of job 007 on, to 8 times as many rows as in the equal-training match, and watch it.

"no spin on time" stopped after 4 passes over the best plays of the ten shards, 39M rows. It goes on from there, with
its weights, optimiser and running mean as they were, up to PASSES passes, 155M rows. Now half of the plays come in the
mirror, so that it doesn't learn the games by heart. Every pass takes about 5 minutes and leaves a checkpoint. The job
can be stopped at any time: run again, it goes on after the last whole pass.

Then it plays the longest trained Nexto bot and its own former self, all as the bot plays best (recorded kick-offs and
flicks). Those are rules of ours that the network hasn't learned, so then it plays by its network alone, which is what
counts for the final bot. The viewer opens with the first of the matches. Nothing is downloaded or deleted. Needs the
finished job 007 (clean_shards.py).

Neither of these trains anything. --alone plays without the viewer: the bot against the Nexto bot with our rules on both
sides, then by the network alone after all passes, after half of them, and as it was before. --new-games looks whether the
later passes still taught the bot something about games it has never seen (new_games.py).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import clean_shards as C
from equal_training import BATCH, line_up

PASSES = 16
SPEED = 31000  # rows a second in job 007


def score_alone(args, data, prefix, done):
    """What the passes so far are worth, on people's plays in new games or in matches."""
    import compare_bots
    from new_games import compare

    C.stage("Rows each bot learned from, repeats included")
    files, _ = line_up()
    nexto = [name for name in files if name.startswith("Nexto bot")][-1]
    bots = {name: path for name, path in files.items() if str(path).startswith(prefix)}
    if args.new_games:
        C.stage("Does it still get better on games it has never seen?")
        return compare(bots, data, args.device, range(args.shards))
    after = {int(path.stem.removeprefix(Path(prefix).name + "_")): name for name, path in bots.items()}
    new, half, former = after[done], after[max(done // 2, C.PASSES)], after[C.PASSES]
    C.stage("Matches: first with our kick-off recordings and flick rule on both sides, then by the network alone")
    matches = [(nexto + C.FLICKS, new + C.FLICKS)] + [(nexto + C.COOL, bot + C.COOL) for bot in dict.fromkeys((new, half, former))]
    results = C.play_all(matches, files, args.device, args.games, args.steps or compare_bots.STEPS, args.workers)
    C.stage("Summary")
    print("\n".join(results), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--passes", type=int, default=PASSES)
    p.add_argument("--shards", type=int, default=C.SHARDS)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--device", default="cuda")
    p.add_argument("--alone", action="store_true", help="No training and no viewer, only the matches that say most")
    p.add_argument("--new-games", action="store_true", help="No training and no matches, only the check on new games")
    args = p.parse_args()

    import torch
    import compare_bots
    from main import Model
    from model.train import Optimise
    from retrain_v4 import find_data

    C.stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    data = find_data()
    source = sorted((data / "processed").glob("best-plays-v2-lead*/gc"))
    old = sorted(data.parent.glob(f"checkpoint_v4_no-spin-on-time_*-mean_{C.PASSES}.pt"))
    if len(source) != 1 or len(old) != 1:
        C.stop("this needs the finished job 007-human-copies.")
    prefix = str(old[0]).removesuffix(f"_{C.PASSES}.pt")
    done = max(n for n in range(C.PASSES, args.passes + 1) if Path(f"{prefix}_{n}.pt").exists())
    if args.alone or args.new_games:
        return score_alone(args, data, prefix, done)
    plays = [C.with_labels(C.open_cleaned(source[0], i), source[0] / f"shard_{i:05d}.on-time") for i in range(args.shards)]
    rows = sum(shard.rows for shard in plays)
    print(f"It has made {done} of {args.passes} passes over {rows:,} rows. The rest takes about "
          f"{(args.passes - done) * rows / SPEED / 60:.0f} minutes, the matches 25. Then the viewer opens.\n"
          "To stop, close the window. The next double-click goes on after the last whole pass.", flush=True)
    if shutil.disk_usage(data).free < 5e9:
        C.stop("less than 5 GB of the disk are free.")

    if done < args.passes:
        C.stage(f"Training: passes {done + 1} to {args.passes}")
        torch.manual_seed(67 + done)
        start = time.monotonic()
        Optimise(epochs=args.passes, minibatch_size=BATCH, shards=plays, model=C.hide_spin(Model()), device=args.device, log_every=1000,
                 checkpoint_prefix=prefix, label_version="v4", average=C.AVERAGE, mirror=True, go_on=f"{prefix}_{done}.pt")
        print(f"Took {C.minutes(start)}. Saved next to the data folder.", flush=True)
        torch.cuda.empty_cache()  # the processes that play need the room

    C.stage("Matches")
    print("Rows each bot learned from, repeats included:")
    files, _ = line_up()
    nexto, new = ([name for name in files if name.startswith(kind)][-1] for kind in ("Nexto bot", "no spin on time"))
    before = next(name for name, path in files.items() if path == old[0])
    alone = [(nexto + how, bot + how) for bot in (new, before) for how in (C.COOL, "")]
    others = nexto + C.STEADY, nexto + C.FLICKS, before + C.FLICKS  # in job 012 the former self scored -0.85 and -1.21 against the first two
    results = C.play_all([*((other, new + C.FLICKS) for other in others), *alone], files, args.device, args.games, args.steps or compare_bots.STEPS, args.workers)
    C.stage("Summary")
    print("\n".join(results), flush=True)

    C.stage("The viewer")
    first = []
    for other, line in zip(others[:2], results):
        result = " ".join(line[line.index("won "):line.index(", goals")].split())
        first += ["--first", new + C.FLICKS, str(files[new]), other, str(files[nexto]), result]
    subprocess.run([sys.executable, str(Path(__file__).with_name("watch.py")), "--steps", str(args.steps), *first], check=True)


if __name__ == "__main__":
    main()
