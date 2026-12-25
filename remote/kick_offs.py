"""Kick-offs as people play them: a recorded run-up is driven move by move until the ball has been hit.

kick_offs.csv has 40 run-ups for each of the five starting spots: the spot, then one move of
actions_279.csv per decision. They come from 5,401 kick-offs in public replays of top-rank 1v1 games,
labelled by an IDM. Each was driven again in RocketSim, and the first ones at the ball were kept.
"""
from pathlib import Path

import numpy as np

from bc_loader import load_action_table
from calm import HIT, restarted

SPOTS = np.array([[-2048, -2560], [-256, -3840], [0, -4608], [256, -3840], [2048, -2560]])  # seen from the car's own side


class KickOffs:
    """Remembers where each game is in its run-up, so use one per bot and match."""

    def __init__(self, seed=0):
        saved = np.loadtxt(Path(__file__).with_name("kick_offs.csv"), delimiter=",", dtype=int)
        self.spot, self.moves = saved[:, 0], load_action_table()[saved[:, 1:]]
        self.rng, self.run, self.step = np.random.default_rng(seed), None, None

    def __call__(self, controls, obs):
        """The bot's own controls [n, 8], with those of a run-up in the games where the ball waits to be hit."""
        end = self.moves.shape[1]
        if self.run is None:
            self.run, self.step = np.zeros(len(obs), int), np.full(len(obs), end)
        for g in np.flatnonzero(restarted(obs)):
            spot = np.abs(SPOTS - obs[g, :2] * [4096, 6000]).sum(1).argmin()
            self.run[g], self.step[g] = self.rng.choice(np.flatnonzero(self.spot == spot)), 0
        self.step[obs[:, HIT] > .5] = end
        on = self.step < end
        controls[on] = self.moves[self.run[on], self.step[on]]
        self.step[on] += 1
        return controls
