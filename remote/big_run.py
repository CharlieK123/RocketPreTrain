"""The big run with one of the four networks of equal_minutes.py: the best bot's recipe on our own kernels, in 1 to 2 hours instead of 10.

The best bot is the big run with own FFNs (all_improvements.py --all --nexto --plain --ffn own). This one learns from the same plays of the same shards and from the same
rows of Nexto's, in the same order and as often, with the same labels, optimiser, rates and running mean. The network is what differs, and with it how the numbers of a
row are dealt out to its tokens. What had to differ too:

  kernels     it learns in float16 on our own ones (model/card.py). In job 053 a bot that did was as good as one that learned as usual
  dice        which rows are turned round, and which learned kick-offs stand in for people's, falls in another way, as it does in any two trainings
  pools       the last rows of each, too few for a batch, are left out (stream.py). That's fewer than 1 in 600
  next tank   the small network that draws it is taken from the best bot, not taught once more

After each pass it plays the best bot as that was after the same pass, and at the end also older bots, all by the network alone at temperature 0.5 (quick_matches.py).

It can be closed at any time. Each quarter of a pass leaves a checkpoint, and the next start goes on after the last one. equal_minutes.py has to have run before, because
it finds out whether our kernels work on this card.

    python remote/big_run.py --network "1 + 3"
    python remote/big_run.py --network "1 + 3" --watch      # its newest checkpoint against the best bot, in the viewer
"""
import argparse
import gc
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE.parent), str(HERE)) if p not in sys.path]

from equal_minutes import FOUR

BATCHES = 64  # for the loss in games that no bot learned from, as in all_improvements.py


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", choices=FOUR, required=True)
    p.add_argument("--watch", action="store_true", help="No training: the viewer with its newest checkpoint against the best bot")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--steps", type=int, default=0, help="Batches in all. For testing only")
    p.add_argument("--match-steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import numpy as np
    import torch
    import all_improvements as A
    import clean_shards as C
    import compare_bots
    from every_play import Plays
    from ffn_test import ROOM
    from model.entity import network
    from model.train import Optimise
    from prepare_shards import FOLDER
    from quick_matches import PLAIN, Book
    from retrain_v4 import find_data
    from same_training import falling
    from side_by_side import NETWORKS, said
    from stream import Stream

    C.stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    data, clock, cuda = find_data(), time.perf_counter, args.device == "cuda"
    home, free = data.parent, shutil.disk_usage(data).free
    match_steps = args.match_steps or compare_bots.STEPS

    def run_of(kind):
        """The checkpoints of the big run with a network of this kind, one for each quarter of a pass."""
        return A.checkpoints(home, f"{A.NAME} with Nexto plain {kind}".strip(), "all", A.PASSES * A.PIECES)

    paths, best, big = run_of(args.network.replace("+", "and")), run_of(A.FFNS["own"]), run_of("")
    done = max((n for n, path in enumerate(paths, 1) if path.exists()), default=0)
    if not best[-1].exists():
        C.stop(f"the best bot is missing ({best[-1].name}).")

    if args.watch:
        if not done:
            C.stop(f"there is no checkpoint of {args.network} yet.")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            now = shutil.copy(paths[done - 1], tmp)  # the training deletes it once the next one is there
            files = {A.title(now, f"big run {args.network}"): Path(now), A.title(best[-1], "best bot"): best[-1]}
            new, old = (name + C.COOL for name in files)
            book = C.Book(home / "all_improvements-matches.json", files, args.device, match_steps, args.workers)
            subprocess.run([sys.executable, str(HERE / "watch.py"), "--steps", str(args.match_steps), *book.menu([(old, new)], args.games)], check=True)
        return

    finals = sorted(home.glob("equal_minutes_*-notes.json"), key=lambda file: file.stat().st_mtime)
    known = json.loads(finals[-1].read_text()) if finals else {}
    if "learns" not in known:
        C.stop("the final of the four networks comes first (equal_minutes.py). It finds out whether our own kernels work on this card.")
    if "quick" not in known:
        C.stop("the final of the four networks goes first (equal_minutes.py), it hasn't found out yet how to play matches.")
    print(f"{free / 1e9:.0f} GB of the disk are free. This needs about 2.", flush=True)
    if free < ROOM:
        C.stop(f"it needs {ROOM / 1e9:.0f} GB, to be safe.")
    fast = known["fast"]
    if not fast:
        print("Our own kernels didn't work here in the final, so it learns the usual way, which takes more than twice as long.", flush=True)
    about = torch.load(best[-1], map_location="cpu", weights_only=True)
    learned = int(about["optimizer"]["state"][0]["step"])
    about = {name: about[name] for name in ("tanks", "shards")}

    C.stage("Kick-offs: the run-ups that win the ball drive against each other in the simulator")
    folders, new_games = [data / FOLDER / f"shard_{i:05d}" for i in about["shards"]], [data / FOLDER / f"shard_{A.SHARDS:05d}"]
    plays = A.Lessons(folders, args.device, min(A.MORE_KICK_OFFS, args.steps * A.BATCH or A.MORE_KICK_OFFS), A.NEXTO, plain=True)
    check, unseen = Plays(new_games, best=True, plans=(True, False), air=False, device=args.device), A.NextoPlay("validation", plays, A.BATCH, plain=True)
    usual = A.some_rows(plays, args.device).cpu()
    steps = args.steps or A.PASSES * plays.rows // (A.BATCH - A.NEXTO)
    size = steps // len(paths)
    minutes = size * A.BATCH / known["learns"][args.network] / 60
    print(f"{plays.rows:,} best plays from {len(folders)} shards, {A.PASSES} times over, and {plays.nexto.rows:,} rows of Nexto's own play, a quarter of each batch.\n"
          f"{size * len(paths):,} batches of {A.BATCH:,} rows. The best bot learned from {learned:,}.\n"
          f"Learning takes about {(len(paths) - done) * minutes:.0f} minutes, at the speed that the final found. After each of the {A.PASSES} passes come a few minutes of matches.\n"
          f"Close this window whenever you like. The next double-click goes on, at most {max(1, minutes):.0f} minutes further back.", flush=True)

    def train(n):
        """The n-th quarter of a pass."""
        (turn, piece), start = divmod(n - 1, A.PIECES), clock()
        torch.manual_seed(67)
        gc.collect(), torch.cuda.empty_cache()
        Optimise(epochs=n, minibatch_size=A.BATCH, shards=lambda epoch: Stream(plays, turn, fast in ("recorded", True), piece / A.PIECES)(size), model=network(**NETWORKS[args.network]).scale_to(usual),
                 device=args.device, log_every=max(1, size // 4), checkpoint_prefix=str(paths[0]).removesuffix("_1.pt"), label_version="v2", average=C.AVERAGE, go_on=paths[n - 2] if n > 1 else None,
                 muon=True, lr=A.RATE, rate=falling(steps * A.BATCH), about=about, card=fast and cuda and {"half": torch.float16})
        return clock() - start

    def losses(path):
        """In games that no bot learned from: people's after the first touch, and Nexto's."""
        return [A.foresight(path, itertools.islice(rows(0), BATCHES))[1][0] for rows in (check, unseen)]

    def met(turn):
        """The bot as it is after this pass, and those that it plays then."""
        n, bots = (turn + 1) * A.PIECES - 1, {}
        bots[f"the best bot after pass {turn + 1}"] = best[n]
        if turn == A.PASSES - 1:
            bots |= {"the big run bot": big[-1], "the best ten-shard bot": A.checkpoints(home, f"{A.NAME} with Nexto", A.SHARDS, A.PIECES)[-1]}
        return paths[n], {name: path for name, path in bots.items() if path.exists()}

    ways = list(dict.fromkeys((known["quick"]["way"], PLAIN)))  # to play the quick matches in, if the final found any right. One that fails isn't tried again before the next start

    def matches(turn):
        """A line for each match after this pass, and whether all were played. None is played twice."""
        new, bots = met(turn)
        name, lines = f"{args.network} after pass {turn + 1}", {}
        gc.collect(), torch.cuda.empty_cache()  # the processes that play need the room
        if not known["quick"]["way"]:
            slow = C.Book(home / "big_run-usual-matches.json", {name: new, **bots}, args.device, match_steps, args.workers)
            return [match["line"] for match in slow.play([(other + C.COOL, name + C.COOL) for other in bots], args.games)], True
        book = Book(home / "big_run-matches.json", {name: new, **bots}, args.device, args.workers, match_steps)
        for book.way in ways[:]:
            try:
                book.play([(name, other) for other in bots if other not in lines], args.games)
            except Exception as error:
                print(f"The matches stopped with {book.way}: {said(error)}", flush=True)
                ways.remove(book.way)
            for other in bots:
                if (key := book.key((name, other), args.games)) in book.played:
                    more = np.subtract(*np.array(book.played[key][0]).T)
                    lines[other] = (f"{name} v {other}: won {(more > 0).sum()}, drew {(more == 0).sum()}, lost {(more < 0).sum()}, {more.mean():+.2f} goals a game "
                                    f"({more.std() / len(more) ** .5:.2f})")
        return [lines[other] for other in bots if other in lines], len(lines) == len(bots)

    results, missing = {}, []

    def judge(turn):
        """The matches after this pass, and how it foresees people and Nexto next to the best bot after the same pass."""
        (lines, whole), (new, bots) = matches(turn), met(turn)
        if not whole:
            missing.append(turn + 1)
        rival = next(iter(bots.values()), None)
        results[turn] = [*lines, "  Loss in games that no bot learned from: people's {:.4f}, Nexto's {:.4f}".format(*losses(new))
                         + (". The best bot's after this pass: {:.4f} and {:.4f}".format(*losses(rival)) if rival == best[(turn + 1) * A.PIECES - 1] else "")]
        print("\n".join(results[turn]), flush=True)

    for turn in range(A.PASSES):
        last = (turn + 1) * A.PIECES
        if done < last:
            C.stage(f"Pass {turn + 1} of {A.PASSES}, about {(last - max(done, last - A.PIECES)) * minutes:.0f} minutes")
        for n in range(max(done, last - A.PIECES) + 1, last + 1):
            try:
                took = train(n)
            except Exception as error:
                C.stop(f"the training stopped: {said(error)}. The next double-click goes on with quarter {n}.")
            A.tidy(paths[:n - 1], True)
            print(f"{n} of {len(paths)} quarters of a pass, {took / 60:.1f} minutes for this one, {size * A.BATCH / took:,.0f} rows a second", flush=True)
        if paths[last - 1].exists():
            C.stage(f"After pass {turn + 1} of {A.PASSES}")
            judge(turn)
    C.stage(f"Result: {args.network} after {size * len(paths) * A.BATCH / 1e6:.0f}M rows")
    print("\n".join(line for lines in results.values() for line in lines) + "\nIn brackets the error of a match. How a training turns out is chance too, which can be 0.2 to 0.3 goals.", flush=True)
    if missing:
        C.stop(f"the training is done, but not all matches after pass {', '.join(map(str, missing))}.")


if __name__ == "__main__":
    main()
