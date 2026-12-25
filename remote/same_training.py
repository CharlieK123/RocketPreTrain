"""Which ideas bring a copy of people closer to the Nexto bot that learned from as many rows.

After the same training the Nexto bot is about 5 goals a game ahead (equal_training.py). Here every bot has
its network, main.Model, and learns from as many rows as the longest trained Nexto bot there is. Eight ideas
are switched on and off in 16 mixes. Each is on in half of them, and next to every other idea it is on as
often as off, so all 16 bots together say what each idea is worth. A second round has 16 other mixes.

  boost plan      told in training which full tank the person is on the way to (errand.py). In matches a small
                  network guesses what a person would do
  touch plan      the same for when the person touches the ball next (touch.py)
  air             sees how fast it turns while its wheels are off the ground
  wheels          sees how fast it turns to the side while its wheels are down
  near the ball   plays within 1,000 units of the ball are seen three times as often
  falling rate    the learning rate falls from twice the usual one to nothing. On average it is as high
  small batches   1,024 rows instead of 2,048, so twice as many steps for the same rows
  mirror          half of the plays are seen in the mirror

Without any of them a bot learns as "no spin on time" of clean_shards.py did: the best quarter of the plays,
V2's labels on time, its own turning, clock and score hidden, and it plays with the running mean of its weights.
Every mix plays the Nexto bot, and "no spin on time" after about as many rows. Goals say more about a bot that
isn't beaten by far, and against another copy of people its play compares best with that of people (style.py).

The ideas that won goals then make the "best mix", trained twice. For a fair comparison the Nexto bot is trained
once more too, with the running mean and those of the winning ideas that work for it as well: the learning rate,
the batches and the mirror. All bots pick their moves steady, and in some of the last matches with recorded kick-offs.

Needs the finished job 007 (clean_shards.py) and no keys, and deletes nothing that was there. It can be stopped at
any time: run again, it goes on after the last finished bot or match.
"""
import argparse
import itertools
import math
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import clean_shards as C
import equal_training as E
import more_shards as M
import style

IDEAS = BOOST, TOUCH, AIR, WHEELS, NEAR, FALLING, SMALL, MIRROR = (
    "boost plan", "touch plan", "air", "wheels", "near the ball", "falling rate", "small batches", "mirror")
FOR_NEXTO = FALLING, SMALL, MIRROR
TOGETHER = 4  # bots are trained before their matches are played
AGAIN = "Nexto bot trained the same way"
SPEED = 31000  # rows a second in job 007


def mixes(round):
    """16 mixes, in random order. Each idea is in 8 of them, each pair of ideas in 4."""
    flip, out = (-1) ** round, []
    for a, b, c, d in itertools.product((-1, 1), repeat=4):
        signs = a, b, c, d, flip * a * b * c, flip * b * c * d, flip * a * c * d, flip * a * b * d
        out.append(tuple(idea for idea, sign in zip(IDEAS, signs) if sign > 0))
    return [out[k] for k in np.random.default_rng(round).permutation(16)]


def worth(found):
    """What each idea changes, with its standard error. found: a number for every mix and round, such as its goals."""
    a = np.array([[1, *((idea in mix) - .5 for idea in IDEAS)] for mix, _ in found])
    y = np.array(list(found.values()))
    change = np.linalg.lstsq(a, y, rcond=None)[0]
    left = y - a @ change
    errors = np.sqrt(left @ left / max(len(y) - len(change), 1) * np.diag(np.linalg.pinv(a.T @ a)))
    return dict(zip(IDEAS, zip(change[1:], errors[1:])))


def falling(rows):
    """What the learning rate is multiplied by after n of all rows: up in a moment, then down from 2 to 0. The mean is 1."""
    return lambda n: min(1, .01 + 20 * n / rows) * (1 + math.cos(math.pi * min(1, n / rows)))


def only(rows, batches):
    """Pass after pass, until so many rows have been seen."""
    for epoch in itertools.count():
        for batch in batches(epoch):
            yield batch
            rows -= len(batch.top1)
            if rows <= 0:
                return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--hours", type=float, default=6.5, help="No new mixes after this long, once the first round is done")
    p.add_argument("--games", type=int, default=256, help="A match of the last bots. The mixes play half as many")
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--rows", type=int, default=0, help="Of training, for testing only")
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--ten", type=int, default=C.SHARDS, help="Shards that clean_shards.py used, for testing only")
    p.add_argument("--plans", type=float, default=.1, help="Stop if fewer of the rows have a full tank ahead, or a touch")
    p.add_argument("--reserve", type=float, default=10, help="GB of the disk that stay free")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    import compare_bots
    from every_play import Plays
    from loader import build_obs_loader, open_prepared
    from main import Model
    from model.train import Optimise
    from pick_plays import Value
    from retrain_v4 import find_data

    C.stage("Checks before anything is written")
    begin = time.monotonic()
    if args.device == "cuda" and not torch.cuda.is_available():
        C.stop("PyTorch cannot see the GPU.")
    data = find_data()
    home, ten = data.parent, range(args.ten)
    source = sorted((data / "processed").glob("best-plays-v2-lead*/gc"))
    people = E.named("no spin on time", home.glob("checkpoint_v4_no-spin-on-time_*-mean_*.pt"))
    folder = next((r / "checkpoints/nexto_exact" for r in (Path.cwd(), home) if (r / "checkpoints/nexto_exact/epoch_001.pt").is_file()), None)
    if len(source) != 1 or not people or not folder:
        C.stop("this needs the finished job 007-human-copies.")
    nexto = E.named("Nexto bot", folder.glob("epoch_*.pt"))
    rival = [*nexto][-1]
    before = min(people, key=lambda name: abs(math.log(people[name][0] / nexto[rival][0])))
    files, rows = {name: path for name, (_, path) in (nexto | people).items()}, args.rows or nexto[rival][0]
    each = (rows / SPEED / 60 + 3.2) / 60
    print(f"Every bot learns from {rows:,} rows, as \"{rival}\" did. The closest bot of job 007 is \"{before}\".\n"
          f"The plan: {16 * args.rounds} mixes, about {60 * each:.0f} minutes each with their matches, and an hour for the last bots, "
          f"together about {.4 + 16 * args.rounds * each + 1:.0f} hours. It can be stopped at any time. Run again, it goes on from there.")
    if (M.plans(open_prepared("gc", 0, data)) >= 0).mean(0).min() < args.plans:
        C.stop("the rows hardly show any full tanks picked up, or any touches.")
    lead = int(source[0].parent.name[-1])
    kept = [data / f"processed/every-play-v2-lead{lead}/gc/shard_{i:05d}" for i in ten]
    need = args.reserve + sum(not path.exists() for path in kept) * M.GB["kept"] + M.GB["Nexto's play"] + 3  # 3 for the bots
    if shutil.disk_usage(data).free < need * 1e9:
        C.stop(f"less than {need:.0f} GB of the disk are free.")

    C.stage("Keeping all plays of the ten shards")
    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
        for i in ten:
            if not kept[i].exists():
                M.keep_plays(pool, Value.load().to(args.device), data, open_prepared("gc", i, data), i, kept[i].parent, lead, args.device)
    print(f"Took {C.minutes(begin)} so far.", flush=True)
    book = C.Book(home / f"same_training_{rows}-lead{lead}.json", files, args.device, args.steps or compare_bots.STEPS, args.workers)

    def file_of(mix, seed, own_play):
        what = "+".join(idea.replace(" ", "-") for idea in mix) or "nothing"
        return home / f"checkpoint_v4_{'nexto' if own_play else 'mix'}_{what}_{rows}-lead{lead}-seed{seed}_1.pt"

    def train(name, mix, seed, own_play=None):
        """One bot, from people's plays or from Nexto's own_play."""
        files[name] = path = file_of(mix, seed, own_play)
        if path.exists():
            return
        size = E.BATCH // 2 if SMALL in mix else E.BATCH
        plays = Plays(kept, True, (BOOST in mix, TOUCH in mix), size=size, device=args.device, seed=seed,
                      near=3 if NEAR in mix else 1, yaw=WHEELS in mix)
        if own_play:
            def plays(epoch):
                return build_obs_loader([own_play], size, epoch=epoch, device=args.device)

        C.stage(f"Training: {name}")
        torch.manual_seed(seed)
        model, start = Model(), time.monotonic()
        if not own_play and AIR not in mix:
            C.hide_spin(model, only_in_the_air=True)
        Optimise(epochs=1, minibatch_size=size, shards=lambda _: only(rows, plays), model=model, device=args.device, log_every=2000,
                 label_version="v2", checkpoint_prefix=str(path).removesuffix("_1.pt"), average=C.AVERAGE, mirror=MIRROR in mix,
                 rate=falling(rows) if FALLING in mix else None)
        print(f"Took {C.minutes(start)}.", flush=True)

    goals, manner, summary = {}, {}, []
    order = [(mix, round) for round in range(args.rounds) for mix in mixes(round)]
    for k in range(0, len(order), TOGETHER):
        if k >= 16 and time.monotonic() - begin > args.hours * 3600:
            print(f"{args.hours:g} hours are over, no more mixes.", flush=True)
            break
        names = [(f"mix {n}: {', '.join(mix) or 'nothing'}", mix, round) for n, (mix, round) in enumerate(order[k:k + TOGETHER], k + 1)]
        for name, mix, round in names:
            train(name, mix, 67 + round)
        done = book.play([(other + C.STEADY, name + C.STEADY) for name, *_ in names for other in (rival, before)], args.games // 2)
        summary += [match["line"] for match in done]
        for n, (_, mix, round) in enumerate(names):
            goals[mix, round] = done[2 * n]["goals"], done[2 * n + 1]["goals"]
            manner[mix, round] = done[2 * n + 1]["plays"][1]  # against another copy of people
        C.stage(f"Summary, {len(goals)} mixes, {C.minutes(begin)} so far")
        print("\n".join(summary), flush=True)
        if len(goals) >= 16:
            wins = worth({key: np.mean(d) for key, d in goals.items()})
            one, two = (worth({key: d[n] for key, d in goals.items()}) for n in (0, 1))
            odd = worth({key: style.unlike(v) for key, v in manner.items()})
            print(f"\nWhat each idea changes. Goals per game: the mean of both opponents (against {rival}, against {before}). "
                  "Then how unlike people it plays, less is better:")
            print("\n".join(f"  {idea:15s} {w:+.2f} (SE {e:.2f})   ({one[idea][0]:+.2f}, {two[idea][0]:+.2f})   "
                            f"{odd[idea][0]:+.2f} (SE {odd[idea][1]:.2f})"
                            for idea, (w, e) in sorted(wins.items(), key=lambda i: -i[1][0])), flush=True)

    mix = tuple(idea for idea in IDEAS if wins[idea][0] > 0)
    best = [f"best mix {n}: {', '.join(mix) or 'nothing'}" for n in (1, 2)]
    for n, name in enumerate(best):
        train(name, mix, 167 + n)
    matches = [(rival + how, name + how) for name in best for how in (C.STEADY, C.KICKS)] + [(before + C.STEADY, name + C.STEADY) for name in best]
    both = tuple(idea for idea in mix if idea in FOR_NEXTO)
    own_play = None if file_of(both, 67, True).exists() else M.nexto_play(kept[0].parent.parent.with_name("nexto-play"))
    if own_play or file_of(both, 67, True).exists():
        train(AGAIN, both, 67, own_play or True)
        matches += [(AGAIN + how, name + how) for name in best for how in (C.STEADY, C.KICKS)] + [(rival + C.STEADY, AGAIN + C.STEADY)]
    else:
        print("No finished collection of Nexto's own play here, so the Nexto bot isn't trained again.")
    if own_play:
        M.delete([own_play.path])
    lines = [match["line"] for match in book.play(matches, args.games)]
    C.stage(f"Summary, the last bots, {C.minutes(begin)} in all")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
