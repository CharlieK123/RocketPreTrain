"""Teach the shard bot from all shards that are here, ten times the games it has seen so far. Made for a night.

Shards that aren't rows yet are turned into rows first (prepare_shards.py). Then two bots learn from the best quarter of
every shard's plays, the same ones in the same order, half of them in the mirror:

  all shards no plan      learns as "no spin on time" of job 007 did, with the clock and the score hidden as well
  all shards both plans   is also told what the person was up to: the way to the full tank that they pick up within 3
                          seconds (errand.py), and when they touch the ball next (touch.py). In matches two small
                          networks, taught by people as well, say what a person would now go for

After one pass each they play each other and the longest trained Nexto bot by their networks alone, without recorded
kick-offs or any other rule of ours. The better one goes on up to PASSES passes, about an hour each, and plays the Nexto
bot again after each of them, so the log shows whether it still gets better. The last matches are also played with our rules, to
compare with earlier jobs.

A pass comes in PIECES pieces of about 15 minutes, and each leaves a checkpoint. It can be stopped at any time: run
again, it goes on after the last one. One shard is kept out, to see how well the bots foresee people in new games.
Shards and older bots are only read. Of its own checkpoints it deletes those in the middle of a pass.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import clean_shards as C
from equal_training import BATCH, line_up
from prepare_shards import FOLDER

PASSES, PIECES = 6, 4
FEWEST = 50  # shards. With fewer the night is better spent on something else
SPEED = 30000  # rows a second in jobs 007 and 014
KINDS = "all shards no plan", "all shards both plans"


def foresight(path, batches):
    """How well a bot foresees what people do: its loss, and how often its likeliest move is theirs."""
    import torch
    from model.light import network_of

    batches = list(batches)
    device = batches[0].top1.device
    weights = torch.load(path, map_location="cpu", weights_only=True)["average"]
    model = network_of(weights)
    model.load_state_dict(weights)
    model.to(device).eval()
    loss = same = 0
    with torch.inference_mode():
        for batch in batches:
            odds = model(*batch.objects).float().log_softmax(-1)
            loss -= float((batch.soft_target_probs * odds.gather(-1, batch.topk_ids)).sum())
            same += int((odds.argmax(-1) == batch.top1).sum())
    rows = sum(len(batch.top1) for batch in batches)
    return loss / rows, same / rows


class Bot:
    """One of the two, with its checkpoints."""

    def __init__(self, kind, folders, unseen, home, device, passes, pieces):
        from every_play import Plays

        self.kind, self.device, self.passes, self.pieces = kind, device, passes, pieces
        self.plays = Plays(folders, best=True, plans="plans" in kind, device=device, pieces=pieces)
        self.unseen = Plays([unseen], best=True, plans="plans" in kind, device=device)
        self.prefix = home / f"checkpoint_v4_{kind.replace(' ', '-')}_{len(folders)}-lead1-mean"

    def path(self, piece):
        return Path(f"{self.prefix}_{piece}.pt")

    def name(self, passes):
        return f"{self.kind} {passes} pass{'es' * (passes > 1)}"

    def learn(self, passes):
        """Trains up to this many passes, from the last checkpoint on. Returns the bot's name and its checkpoint."""
        import torch
        from main import Model
        from model.train import Optimise

        end = passes * self.pieces
        done = max((n for n in range(1, end + 1) if self.path(n).exists()), default=0)
        if done < end:
            C.stage(f"Training: {self.kind}, up to {passes} of {self.passes} passes over {self.plays.rows:,} plays, about "
                    f"{(end - done) * self.plays.rows / self.pieces / SPEED / 60:.0f} minutes")
        for n in range(done, end):
            torch.manual_seed(67 + n)
            start = time.monotonic()
            Optimise(epochs=n + 1, minibatch_size=BATCH, shards=self.plays, model=Model(), device=self.device, log_every=5000,
                     checkpoint_prefix=str(self.prefix), label_version="v2", average=C.AVERAGE, mirror=True, go_on=self.path(n) if n else None)
            loss, same = foresight(self.path(n + 1), itertools.islice(self.unseen(0), 64))
            print(f"{self.kind}: {(n + 1) / self.pieces:g} passes, {C.minutes(start)} for the last piece. In games it hasn't seen: loss {loss:.4f}, "
                  f"its likeliest move is the person's {same:.1%} of the time.", flush=True)
            if n % self.pieces:
                self.path(n).unlink()
        return self.name(passes), self.path(end)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--passes", type=int, default=PASSES)
    p.add_argument("--pieces", type=int, default=PIECES)
    p.add_argument("--fewest", type=int, default=FEWEST)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    import compare_bots
    from retrain_v4 import find_data, smoke_test

    C.stage("Checks before anything is written")
    if args.device == "cuda" and not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    data = find_data()
    home = data.parent
    print("Rows the older bots learned from, repeats included:")
    files, _ = line_up()
    nexto, before = ([name for name in files if name.startswith(kind)][-1] for kind in ("Nexto bot", "no spin on time"))

    chosen = home / "all_shards.json"  # a training that goes on must see the same shards
    if not chosen.exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name("prepare_shards.py")), "--device", args.device])
        ready = sorted(int(f.name[6:]) for f in (data / FOLDER).glob("shard_*[0-9]"))
        if len(ready) < args.fewest:
            C.stop(f"only {len(ready)} shards are ready, and it needs {args.fewest}.")
        chosen.write_text(json.dumps({"shards": ready[:-1], "kept out": ready[-1]}))
    about = json.loads(chosen.read_text())
    folders, unseen = [data / FOLDER / f"shard_{i:05d}" for i in about["shards"]], data / FOLDER / f"shard_{about['kept out']:05d}"
    bots = [Bot(kind, folders, unseen, home, args.device, args.passes, args.pieces) for kind in KINDS]
    rows = bots[0].plays.rows
    print(f"{len(folders)} shards, {rows / 1e6:,.1f} million best plays a pass. About {(args.passes + 1) * rows / SPEED / 3600 + .6:.1f} hours in all.\n"
          "To stop, close the window. The next double-click goes on where it was.", flush=True)
    for bot in bots:
        smoke_test(bot.plays, args.device, C.AVERAGE, True)

    book = C.Book(home / "all_shards-matches.json", files, args.device, args.steps or compare_bots.STEPS, args.workers)

    def play(*matches):
        """The matches' lines, and in each the second bot's lead in goals per game."""
        results = book.play(matches, args.games)
        print("\n" + "\n".join(r["line"] for r in results), flush=True)
        summary.extend(r["line"] for r in results)
        return [r["goals"] for r in results]

    summary = []
    for bot in bots:
        files.update([bot.learn(1)])
    plain, told = (bot.name(1) + C.COOL for bot in bots)
    ahead, *nexto_loses_by = play((plain, told), (nexto + C.COOL, plain), (nexto + C.COOL, told))
    lead = (ahead + nexto_loses_by[1] - nexto_loses_by[0]) / 2
    best = bots[lead > 0]
    print(f"\nBoth plans are worth {lead:+.2f} goals a game, from these three matches. So \"{best.kind}\" goes on.", flush=True)
    for passes in range(2, args.passes + 1):
        files.update([best.learn(passes)])
        play((nexto + C.COOL, best.name(passes) + C.COOL))
    now, first = best.name(args.passes), best.name(1)
    play(*((other + how, now + how) for how in (C.COOL, C.FLICKS) for other in dict.fromkeys((first, before, nexto)) if other != now),
         (nexto, now))
    C.stage("Summary")
    print("\n".join(dict.fromkeys(summary)), flush=True)


if __name__ == "__main__":
    main()
