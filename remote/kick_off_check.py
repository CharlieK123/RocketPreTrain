"""What do recorded kick-offs and flicks win, and does the copy of people still stop on its way to a kick-off ball?

Charlie saw it stop just before the ball from the side spots, and never flip on the way. Until then a rule kept it from
jumping and held full throttle until the ball was 1,000 units away ("steady"). From there on it was free, and like a
person who fakes the kick-off it braked. Now it drives a recorded run-up of a person, with its flips, until the ball
has been hit (kick_offs.py). In "lively" it also jumps, flips and boosts as often as its own odds ask for. "With flicks"
is for the other thing Charlie saw: it carries the ball on its roof into the defender and never flicks it.

First whole matches of the copy of people after all its training against the longest trained Nexto bot. Then, by
starting spot over kick-offs of at most SECONDS: who gets to the ball first, how often the bot stops on the way and
whether it flips. Then the viewer, if wanted. Trains nothing and only reads what is there.
"""
import argparse
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import clean_shards as C

SECONDS = 10
FAST, SLOW = 800, 500  # units a second. A car that has been faster than FAST and gets slower than SLOW before the ball is hit has stopped
SPOTS = {2048: "side", 256: "off centre", 0: "centre"}  # how far to the side the car starts


def part(job):
    """Worker: some kick-offs of one bot, half of them as orange. A row for each."""
    import torch
    from nexto_bc import FPS, Match

    names, files, device, count, seed = job
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    bots = [C.player(name, files, device, 2 * seed + k) for k, name in enumerate(names)]
    matches, rows = [Match() for _ in range(count)], np.arange(count)
    side = np.stack([rows % 2, 1 - rows % 2], 1)  # the car that each bot drives
    for m in matches:
        m.new_game()
    spot = np.array([abs(list(m.state.cars.values())[0].physics.position[0]) for m in matches])
    touch, near = np.full((count, 2), np.inf), np.full(count, np.nan)
    fast, stopped, flipped, goal, after = (np.zeros(count) for _ in range(5))
    for step in range(SECONDS * FPS):
        obs = np.stack([m.observation() for m in matches])
        controls = np.empty((count, 2, 8), np.float32)
        for k, bot in enumerate(bots):
            controls[rows, side[:, k]] = bot.act(obs[rows, side[:, k]])
        for g, m in enumerate(matches):
            if goal[g]:
                continue
            waiting = not m.hit
            m.step(controls[g])
            if any(m.scores):
                goal[g], after[g] = 1 if m.scores[side[g, 0]] else -1, step
                continue  # the cars are back on their spots
            cars = [list(m.state.cars.values())[k] for k in side[g]]
            for k, car in enumerate(cars):
                if car.ball_touches:
                    touch[g, k] = min(touch[g, k], step)
            if waiting:
                car = cars[0].physics
                speed = np.linalg.norm(car.linear_velocity)
                fast[g] = max(fast[g], speed)
                flipped[g] = flipped[g] or cars[0].is_flipping
                if fast[g] > FAST and speed < SLOW and not stopped[g]:
                    stopped[g], near[g] = 1, np.linalg.norm(m.state.ball.position - car.position)
    for m in matches:
        m.close()
    return np.stack([spot, touch[:, 0], touch[:, 1], stopped, near, flipped, goal, after], 1)


def check(pairs, files, device, count, workers):
    """Play `count` kick-offs of every pair and print what the first bot of each did."""
    parts = max(1, min(workers, 8, count // 8))
    with ProcessPoolExecutor(parts, multiprocessing.get_context("spawn")) as pool:
        jobs = [(pair, [pool.submit(part, (pair, files, device, count // parts, seed)) for seed in range(parts)]) for pair in pairs]
        for (bot, other), some in jobs:
            rows = np.concatenate([job.result() for job in some])
            print(f"\n{bot}, against {other}\n  {'starts':11s}{'kick-offs':>10s}{'first at ball':>15s}{'stops':>7s}{'at units':>10s}{'flips':>7s}"
                  f"{'scores':>8s}{'concedes':>10s}{'before its touch':>18s}")
            for spot, label in (*SPOTS.items(), (None, "all")):
                r = rows if spot is None else rows[np.abs(rows[:, 0] - spot) < 100]
                if len(r):
                    _, own, others, stopped, near, flipped, goal, after = r.T
                    print(f"  {label:11s}{len(r):10d}{((own <= others) & np.isfinite(own)).mean():15.0%}{stopped.mean():7.0%}"
                          f"{f'{np.nanmedian(near):.0f}' if stopped.any() else '-':>10s}{flipped.mean():7.0%}{(goal > 0).mean():8.0%}"
                          f"{(goal < 0).mean():10.0%}{((goal < 0) & (own > after)).mean():18.0%}", flush=True)


def main():
    import compare_bots
    from equal_training import line_up

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=512, help="Kick-offs of each bot")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    p.add_argument("--steps", type=int, default=0, help="Shorter games, for testing only")
    p.add_argument("--device", default="cuda")
    p.add_argument("--more", action="store_true", help="Also play the copy of people against itself, to split what each change wins")
    p.add_argument("--watch", action="store_true", help="Open the viewer at the end")
    args = p.parse_args()

    print("Rows each bot learned from, repeats included:")
    files, _ = line_up()
    people, nexto = ([name for name in files if name.startswith(kind)][-1] for kind in ("no spin on time", "Nexto bot"))

    matches = [(nexto + C.STEADY, people + C.FLICKS), (nexto + C.STEADY, people + C.KICKS),  # to compare with steady against steady in job 009
               (nexto + C.FLICKS, people + C.FLICKS)]  # both sides pick the same way
    if args.more:
        matches += [(people + C.KICKS, people + C.LIVELY), (people + C.LIVELY, people + C.FLICKS)]
    C.stage(f"{len(matches)} matches of {args.games} games, about {3 * len(matches)} minutes")
    summary = C.play_all(matches, files, args.device, args.games, args.steps or compare_bots.STEPS, args.workers)
    C.stage("Summary")
    print("\n".join(summary), flush=True)

    C.stage(f"Kick-offs, {args.count} of each bot, {SECONDS} seconds each")
    start = time.monotonic()
    check([(people + C.STEADY, nexto + C.STEADY), (people + C.KICKS, nexto + C.STEADY), (nexto + C.STEADY, people + C.KICKS)], files,
          args.device, args.count, args.workers)
    print(f"  ({C.minutes(start)})", flush=True)

    if args.watch:
        C.stage("The viewer")
        print("With recorded kick-offs a car drives a run-up of a person until the ball has been hit. Everything after that is the bot's own play.")
        first = []
        for (orange, blue), line in zip(matches[:3], summary):
            result = " ".join(line[line.index("won "):line.index(", goals")].split())
            first += ["--first", blue, str(files[people]), orange, str(files[nexto]), result]
        subprocess.run([sys.executable, str(Path(__file__).with_name("watch.py")), "--steps", str(args.steps), *first], check=True)


if __name__ == "__main__":
    main()
