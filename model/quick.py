"""A quick network for PPO: the plain layers of model/light.py with everything that main.Model sees.

PPO plays and learns many more rows than there are in the shards, so it gets only as far as a row is cheap. Rows a second
on one processor core, with the numbers of model/sight.py worked out for every row:

                    weights   plays    learns
  main.Model        7.1M       3,300      950
  Quick(1024)       2.9M      34,000   12,500
  Quick(512)        0.9M      64,000   27,000
  Quick(256)        0.3M      88,000   51,000

On a graphics card that can be quite different, remote/speed.py measures it. All small bots of the lab are Quick(512).
What a bot isn't meant to see is hidden in the rows, as for main.Model.
"""
import torch

from model.light import Light
from model.sight import FINE, SIZE, closer, sights


class Quick(Light):
    SIZE = 234 + SIZE + sum(FINE)

    def __init__(self, width=512, action_space=279, unseen=()):
        super().__init__(width, action_space, unseen)

    def features(self, x):
        x = x * self.seen
        return torch.cat([x, sights(x), closer(x)], 1)
