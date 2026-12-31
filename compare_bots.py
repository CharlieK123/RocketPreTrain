"""Headless matches between two trained bots, with closed-loop driving metrics.

    python compare_bots.py checkpoint_v4_1.pt checkpoint_v4_orientfix_1.pt --games 16

Each game is five simulated minutes with sides swapped every other game. Accepts
279-action replay checkpoints and 90-action exact Nexto checkpoints. A checkpoint that also
holds the running mean of its weights plays with that.
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from nexto_bc import DIMS, FPS, Match

STEPS = 300 * FPS
KICKOFF = 6 * FPS  # a goal within so many steps of a kick-off was decided by it


class Bot:
    def __init__(self, path, device, greedy=False, last=False):
        from bc_loader import load_action_table
        from model.light import network_of

        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.model = network_of(saved["model"]).to(device).eval()
        actions = list(saved["model"].values())[-1].shape[0]
        self.table = saved["action_table"].numpy() if "action_table" in saved else load_action_table()
        if len(self.table) != actions:
            raise ValueError(f"{path}: {actions} outputs but {len(self.table)} actions")
        self.model.load_state_dict(saved["model"] if last else saved.get("average", saved["model"]), strict=True)
        self.device, self.greedy = device, greedy
        self.tanks = saved.get("tanks")  # the small network that goes with the bot, see remote/tanks.py

    @torch.inference_mode()
    def act(self, obs):
        x = torch.from_numpy(obs).to(self.device)
        logits = self.model(*x.split(DIMS, -1)).float()
        ids = logits.argmax(-1) if self.greedy else torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
        return self.table[ids.cpu().numpy()]


class Stats:
    """Running totals for one bot in one game."""
    def __init__(self):
        self.t = dict.fromkeys(("touches", "wheels", "wall", "stuck", "speed", "toward", "boost", "tanks",
                                "flips", "landings", "clean", "kickoff_goals"), 0.0)
        self.live = self.air = 0
        self.fuel = 100
        self.flipping = self.bad = False

    def update(self, car, ball):
        if car.is_demoed:
            self.air, self.flipping, self.bad = 0, False, False
            return
        t, p = self.t, car.physics
        up = float(p.up[2])
        ground = bool(car.on_ground)
        # Lying on the roof or side near the floor, with too few wheels down to drive.
        stuck = not ground and p.position[2] < 80 and up < .3
        to_ball = ball - p.position
        self.live += 1
        t["touches"] += car.ball_touches > 0
        t["wheels"] += ground
        t["wall"] += ground and up < .5
        t["stuck"] += stuck
        t["speed"] += float(np.linalg.norm(p.linear_velocity))
        t["toward"] += float(p.linear_velocity @ to_ball / max(np.linalg.norm(to_ball), 1.0))
        t["boost"] += car.boost_amount
        t["tanks"] += car.boost_amount > 98.5 and car.boost_amount - self.fuel > 13  # a small pad gives 12
        self.fuel = car.boost_amount
        t["flips"] += bool(car.is_flipping) and not self.flipping
        self.flipping = bool(car.is_flipping)
        if ground:
            # A landing counts once the car has been off its wheels for half a second.
            if self.air >= FPS // 2:
                t["landings"] += 1
                t["clean"] += not self.bad
            self.air, self.bad = 0, False
        else:
            self.air += 1
            self.bad |= stuck


def move(bot, obs, matches, cars):
    """A bot's controls for its car in each match. The real Nexto (remote/real_nexto.py) looks at the matches itself."""
    return bot.act_in(matches, cars) if hasattr(bot, "act_in") else bot.act(obs)


def play(a, b, games, seed=0, steps=STEPS, watch=None):
    """Return goals [games, 2] and Stats [games][2], always in (a, b) order.

    watch: called at every step with what both bots see [games, 2, 234] and whether each car [games, 2] is on
    the field and wasn't just put on a kick-off spot.
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    matches = [Match() for _ in range(games)]
    stats = [(Stats(), Stats()) for _ in range(games)]
    # side[g, k] is the car index bot k drives in game g.
    side = np.array([(g % 2, 1 - g % 2) for g in range(games)])
    rows = np.arange(games)
    kickoff = [0] * games  # step of each game's last kick-off
    try:
        for m in matches:
            m.new_game()
        for step in range(steps):
            obs = np.stack([m.observation() for m in matches])
            if watch:
                watch(obs[rows[:, None], side], np.array([[not car.is_demoed and kickoff[g] < step for car in m.state.cars.values()]
                                                          for g, m in enumerate(matches)])[rows[:, None], side])
            controls = np.empty((games, 2, 8), np.float32)
            for k, bot in enumerate((a, b)):
                controls[rows, side[:, k]] = move(bot, obs[rows, side[:, k]], matches, side[:, k])
            for g, m in enumerate(matches):
                before = tuple(m.scores)
                m.step(controls[g])
                cars = list(m.state.cars.values())
                for k in range(2):
                    stats[g][k].update(cars[side[g, k]], m.state.ball.position)
                    if step - kickoff[g] < KICKOFF:
                        stats[g][k].t["kickoff_goals"] += m.scores[side[g, k]] - before[side[g, k]]
                if tuple(m.scores) != before:
                    kickoff[g] = step + 1
        goals = np.array([[m.scores[side[g, k]] for k in range(2)] for g, m in enumerate(matches)])
    finally:
        for m in matches:
            m.close()
    return goals, stats


def report(names, goals, stats, seed=0):
    games = len(goals)
    diff = goals[:, 1] - goals[:, 0]
    draws = np.random.default_rng(seed).choice(diff, (10_000, games)).mean(1)
    low, high = np.percentile(draws, [2.5, 97.5])
    print(f"\n{names[1]} vs {names[0]}: {games} games, "
          f"won {(diff > 0).sum()}, drew {(diff == 0).sum()}, lost {(diff < 0).sum()}")
    print(f"Goal difference per game: {diff.mean():+.2f} (95% interval {low:+.2f} to {high:+.2f})")
    minutes = [sum(s[k].live for s in stats) / FPS / 60 for k in range(2)]

    def total(key):
        return [sum(s[k].t[key] for s in stats) for k in range(2)]

    wide = max(16, *(len(n) + 2 for n in names))

    def line(label, values, form):
        print(f"  {label:34s}" + "".join(f"{format(v, form):>{wide}s}" for v in values))

    print(f"  {'':34s}" + "".join(f"{n:>{wide}s}" for n in names))
    line("goals per game", goals.mean(0), ".2f")
    line(f"  within {KICKOFF // FPS} s of a kick-off", [v / games for v in total("kickoff_goals")], ".2f")
    for label, key in (("ball touches per minute", "touches"), ("flips per minute", "flips"),
                       ("full boost tanks per minute", "tanks")):
        line(label, [v / m for v, m in zip(total(key), minutes)], ".1f")
    line("clean landings", [c / max(n, 1) for c, n in zip(total("clean"), total("landings"))], ".1%")
    frames = [m * 60 * FPS for m in minutes]
    for label, key, form in (("time with wheels down", "wheels", ".1%"), ("time driving on walls", "wall", ".1%"),
                             ("time stuck on roof or side", "stuck", ".1%"), ("average speed (uu/s)", "speed", ".0f"),
                             ("average speed towards ball", "toward", ".0f"), ("average boost", "boost", ".0f")):
        line(label, [v / f for v, f in zip(total(key), frames)], form)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--games", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--greedy", action="store_true", help="Most likely action instead of sampling")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.games < 1:
        p.error("--games must be positive")
    bots = [Bot(path, args.device, args.greedy) for path in (args.a, args.b)]
    start = time.monotonic()
    goals, stats = play(*bots, args.games, args.seed)
    report([args.a.stem, args.b.stem], goals, stats)
    print(f"{time.monotonic() - start:.0f}s")


if __name__ == "__main__":
    main()
