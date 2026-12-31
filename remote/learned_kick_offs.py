"""Kick-offs to learn from, in which every press fits what the car does.

A shard's own labels don't: pressed again in RocketSim they take the car to the ball in 17% of people's kick-offs, mostly
because the second jump press of a flip is missing. A bot that learns them stops before the ball in 20% of its kick-offs.

learned_kick_offs.csv has 40 run-ups for each of the five starting spots: the spot, then one move of actions_279.csv per
decision. They are people's kick-offs from public replays of top-rank 1v1 games. A search found, decision by decision, the
moves that take a simulated car along the player's recorded path. Then the run-ups met each other in the simulator, and the
ones after which the ball went furthest towards the other half were kept.

rows() lets them drive against each other in the match simulator and writes down what each car sees and does. It is for
training only: the rows take the place of a shard's rows before the first touch. In play the bot drives its kick-offs itself.
"""
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent)) if p not in sys.path]
from bc_loader import load_action_table  # noqa: E402
from nexto_bc import Match  # noqa: E402

SPOTS = np.array([[-2048, -2560], [-256, -3840], [0, -4608], [256, -3840], [2048, -2560]])  # seen from the car's own side


def load(path=HERE / "learned_kick_offs.csv"):
    """The spot [200] and the moves [200, 45] of each run-up."""
    saved = np.loadtxt(path, delimiter=",", dtype=int)
    return saved[:, 0], saved[:, 1:]


def rows(count, seed=0, run_ups=None):
    """What both cars see on their way to the ball, and what they do, in kick-offs of these run-ups against each other.

    A dict of arrays, at least `count` rows long:
    inputs [n, 234]: the live observation, seen from the car's own side,  move [n]: number of the 279,
    left [n]: decisions until the ball is hit, 1 in the last row,  first [n]: this car is the one that hits it (both can be),
    run_up [n]: number of the run-up,  start [n]: first row of a run-up. The rows of a run-up follow each other.
    """
    spot, moves = load() if run_ups is None else run_ups
    table, rng, match = load_action_table(), np.random.default_rng(seed), Match()
    kept, n = [], 0
    random.seed(seed)  # rlgym draws the starting spots with it
    try:
        while n < count:
            match.new_game()
            seen, run = [], None
            for step in range(moves.shape[1]):
                inputs = match.observation()
                if run is None:
                    here = [np.abs(SPOTS - x[:2] * [4096, 6000]).sum(1).argmin() for x in inputs]
                    run = np.array([rng.choice(np.flatnonzero(spot == s)) for s in here])
                seen.append(inputs)
                match.step(table[moves[run, step]])
                if match.hit:
                    break
            else:
                continue  # both missed the ball
            first = [match.state.cars[agent].ball_touches > 0 for agent in match.state.cars]
            for me in (0, 1):
                k = len(seen)
                kept.append(dict(inputs=np.stack(seen)[:, me], move=moves[run[me], :k].astype(np.int16), left=np.arange(k, 0, -1, dtype=np.int16),
                                 first=np.full(k, first[me]), run_up=np.full(k, run[me], np.int16), start=np.arange(k) == 0))
                n += k
    finally:
        match.close()
    return {q: np.concatenate([part[q] for part in kept]) for q in kept[0]}
