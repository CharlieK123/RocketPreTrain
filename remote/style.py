"""How players play, counted the same way for people in the replays and for bots in their matches.

Both are read from the rows that the bots see, 15 a second, from the first touch after a kick-off to the next goal.
People differ, so their numbers are kept per player and game: the average, and between which two numbers 8 of 10 lie.
`unlike` says how far a bot is from the average person, in units of how much people differ, averaged over all numbers.
A real person is about 0.8 away.

    watch = Watch()                                        # one per match
    compare_bots.play(a, b, games, seed, steps, watch)
    print(table({"bot a": numbers(*watch.sums)[0]}))

PEOPLE comes from 439 times a player played a game of 1v1, in public replays of the top ranks (of_people).
"""
import json
from pathlib import Path

import numpy as np

import touch
from calm import CONTACT, HIT

FPS = 15
MINUTE, ROW, TOUCH = "per minute", "per row", "per touch"
NUMBERS = (("ball touches per minute", MINUTE, ".1f"),
           ("  with the other car close by", MINUTE, ".1f"),
           ("shots on goal per minute", MINUTE, ".2f"),
           ("touches with wheels off the ground", TOUCH, ".0%"),
           ("speed when touching the ball", TOUCH, ".0f"),
           ("speed the ball gains towards the goal", TOUCH, ".0f"),
           ("flips per minute", MINUTE, ".1f"),
           ("full boost tanks per minute", MINUTE, ".1f"),
           ("small boost pads per minute", MINUTE, ".1f"),
           ("boost used per minute", MINUTE, ".0f"),
           ("boost in the tank", ROW, ".0f"),
           ("time behind the ball", ROW, ".0%"),
           ("time nearer to the ball than the other", ROW, ".0%"),
           ("time within 250 units of the ball", ROW, ".0%"),
           ("distance to the ball", ROW, ".0f"),
           ("time with wheels down", ROW, ".0%"),
           ("time driving on walls", ROW, ".0%"),
           ("time at top speed", ROW, ".0%"),
           ("speed", ROW, ".0f"),
           ("speed towards the ball", ROW, ".0f"))
UP, BOOST, FLIPPING = 14, 15, 19  # of the 234 inputs
CLOSE, NEAR = 600, 250  # units
LEAST = 60 * FPS  # rows of a person that say something
PEOPLE = json.loads(Path(__file__).with_name("people_style.json").read_text())


def tally(a, b):
    """What the players of rows [n, 234] did between them and the rows after: what each of NUMBERS adds up, [n, numbers]."""
    was, now, x = touch.facts(a), touch.facts(b), b[:, :57].astype(np.float32)
    ahead, up = x[:, 9:12], x[:, 12:15]
    axes = np.stack([ahead, np.cross(up, ahead), up], 1)
    place, to_ball = x[:, :3] * touch.FIELD, np.einsum("nij,ni->nj", axes, x[:, 48:51]) * touch.FAR
    ball, speed, far, other = place + to_ball, now[:, :3], now[:, 3], now[:, 4]

    # As in touch.labels: the ball's speed jumps, and this car is the nearer one
    hit = np.linalg.norm(speed - was[:, :3] + np.float32([0, 0, 43]), axis=1) > 250
    hit &= (np.minimum(far, was[:, 3]) < 330) & (np.minimum(far, was[:, 3]) <= np.minimum(other, was[:, 4]))
    left = (5120 - ball[:, 1]) / np.maximum(speed[:, 1], 1)  # seconds until the ball is over their goal line
    shot = (left < 3) & (abs(ball[:, 0] + speed[:, 0] * left) < 893) & (ball[:, 2] + speed[:, 2] * left - 325 * left ** 2 < 642)

    fuel, before = x[:, BOOST] * 100, a[:, BOOST].astype(np.float32) * 100
    more, down, fast = fuel - before, x[:, CONTACT] > .5, np.linalg.norm(x[:, 3:6], axis=1) * touch.FAST
    tank = (fuel > 98.5) & (more > 13)  # a small pad gives 12
    return np.column_stack([
        hit, hit & (other < CLOSE), hit & shot, hit & ~down, hit * fast, hit * (speed[:, 1] - was[:, 1]),
        (x[:, FLIPPING] > .5) & (a[:, FLIPPING] < .5), tank, ~tank & (more > 5), np.maximum(-more, 0), fuel,
        place[:, 1] < ball[:, 1], far < other, far < NEAR, far, down, down & (x[:, UP] < .5), fast > 2200, fast,
        (x[:, 3:6] * x[:, 48:51]).sum(1) * touch.FAST * touch.FAR / np.maximum(far, 1)]).astype(np.float64)


def numbers(sums, rows):
    """NUMBERS from what tally adds up over so many rows. sums [..., numbers], rows [...]."""
    sums, rows = np.asarray(sums, float), np.maximum(np.asarray(rows, float), 1)[..., None]
    per = {MINUTE: rows / FPS / 60, ROW: rows, TOUCH: np.maximum(sums[..., :1], 1)}
    return np.concatenate([sums[..., [k]] / per[kind] for k, (_, kind, _) in enumerate(NUMBERS)], -1)


class Watch:
    """Adds up what both bots of a match do, for compare_bots.play. sums: [2, numbers] and rows [2]."""

    def __init__(self):
        self.sums, self.last = [np.zeros((2, len(NUMBERS))), np.zeros(2)], None

    def __call__(self, obs, there):
        """obs [games, 2, 234], there [games, 2]: the car is on the field, and was where it is now from its last row."""
        there = there & (obs[..., HIT] > .5)
        if self.last is not None:
            for k in range(2):
                on = there[:, k] & self.last[1][:, k]
                if on.any():
                    self.sums[0][k] += tally(self.last[0][on, k], obs[on, k]).sum(0)
                    self.sums[1][k] += on.sum()
        self.last = obs, there


def of_people(x, row, who):
    """What PEOPLE holds, from replays. x: what the players saw [n, 234], one player and game after the other. row: when that
    was, one more each time and further on where rows are missing. who: a number for every player and game."""
    hit = x[:, HIT] > .5
    on = np.flatnonzero((row[1:] == row[:-1] + 1) & (who[1:] == who[:-1]) & hit[1:] & hit[:-1])
    sums, rows = np.zeros((who.max() + 1, len(NUMBERS))), np.bincount(who[on], minlength=who.max() + 1)
    for some in np.array_split(on, len(on) // 100_000 + 1):
        np.add.at(sums, who[some], tally(x[some], x[some + 1]))
    one = numbers(sums, rows)[rows >= LEAST]
    people = {"players": len(one), "mean": one.mean(0), "spread": one.std(0), "low": np.quantile(one, .1, 0), "high": np.quantile(one, .9, 0)}
    people["unlike"] = np.mean([unlike(v, people) for v in one])
    return people


def unlike(numbers, people=PEOPLE):
    """How far a bot is from the average person."""
    return float(np.mean(np.abs(np.asarray(numbers) - people["mean"]) / people["spread"]))


def table(bots, people=PEOPLE):
    """Bots beside people. *: outside of what 8 of 10 people do."""
    wide = max(12, *(len(name) + 2 for name in bots))
    lines = [f"  {'':40s}{'8 of 10 people':>18s}" + "".join(f"{name:>{wide}s}" for name in bots)]
    for k, (name, _, form) in enumerate(NUMBERS):
        low, high = people["low"][k], people["high"][k]
        lines.append(f"  {name:40s}{f'{low:{form}} to {high:{form}}':>18s}"
                     + "".join(f"{f'{v[k]:{form}}' + ' *'[not low <= v[k] <= high]:>{wide}s}" for v in bots.values()))
    lines.append(f"  {'how unlike the average person':40s}{people['unlike']:>17.2f} " + "".join(f"{unlike(v, people):>{wide - 1}.2f} " for v in bots.values()))
    return "\n".join(lines)
