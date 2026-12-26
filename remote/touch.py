"""Tell a copy of people when the person's next touch of the ball comes, and let it time its own in play.

A row shows a car near the ball, not whether its driver means to be there first, or when. Told that in
training as well as the way to a full tank (errand.py), the strongest small human copy got nearly level
with the copy of Nexto's choices. Only worth it together with errand.py.

Training: `labels` counts the rows until this car's next touch, if that comes within 2 seconds and before
the other car's. `tell` writes it as five on/off numbers into the inputs of clock and score. The network
must not see those anyway, and it must not blank these inputs itself once they are told.
Play: nobody knows the future there. `Touches` asks a small network, trained on people's rows only, how
likely a person would now touch the ball next, and when, and picks the earliest time with a fair chance.

    left = labels(facts(obs), row, view)         # EVERY row of a shard, before plays are picked. Store this
    obs = tell(obs, spans(left))                 # training rows, before or after the mirror

    touches = Touches(device=device)             # one per bot and match
    obs = tell(obs, touches(obs, restarted))     # each decision

Pick moves with the odds to the power of 1.4 instead of 2 (sharp=1.4) for bots that are told.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from errand import ErrandNet

WEIGHTS = Path(__file__).with_name("touch_net.pt")
INPUTS = 57, 58, 60, 61, 62  # clock, overtime and scores. A touch in 0-3, 4-7, 8-14, 15-22, 23-30 rows
KICK_OFF = 63  # hidden as well
ENDS = 4, 8, 15, 23
AHEAD = 30  # decisions: 2 seconds
FIELD, FAR, FAST = np.float32([4096, 6000, 2044]), 5120, 2300  # what the inputs were divided by


def facts(obs):
    """[n, 5]: the ball's speed in the field's axes, this car's and the other car's distance to the ball."""
    x = np.asarray(obs[:, :57]).astype(np.float32)
    ahead, up = x[:, 9:12], x[:, 12:15]
    axes = np.stack([ahead, np.cross(up, ahead), up], 1)
    ball, other = x[:, 48:51] * FAR, x[:, 26:29] * FAR
    speed = np.einsum("nij,ni->nj", axes, (x[:, 51:54] + x[:, 3:6]) * FAST)
    return np.column_stack([speed, np.linalg.norm(ball, axis=1), np.linalg.norm(ball - other, axis=1)]).astype(np.float32)


def labels(facts, row, view, ahead=AHEAD):
    """For every row the number of rows until this car's next touch, -1 if none within `ahead` or the other car is first.

    row and view (perspective) as in the prepared targets. Rows may come in any order but none may be left
    out. A touch: from one row to the next the ball's speed changes by over 250 units a second more than
    gravity does, and this car is the nearer one, within 330 units.
    """
    order = np.lexsort((row, view))
    r, p, f = np.asarray(row)[order], np.asarray(view)[order], np.asarray(facts)[order]
    n = len(r)
    new = np.r_[True, (r[1:] != r[:-1] + 1) | (p[1:] != p[:-1])]
    age = np.arange(n) - np.maximum.accumulate(np.where(new, np.arange(n), 0))
    change = f[1:, :3] - f[:-1, :3] + np.float32([0, 0, 43])
    hit = np.flatnonzero(~new[1:] & (np.linalg.norm(change, axis=1) > 250))
    own, other = np.minimum(f[hit, 3], f[hit + 1, 3]), np.minimum(f[hit, 4], f[hit + 1, 4])
    after = []
    for k in hit[(own < 330) & (own <= other)], hit[(other < 330) & (other < own)]:
        left = np.full(n, ahead + 1, np.int8)
        for h in range(ahead, -1, -1):  # the next touch wins over a later one
            ok = age[k] >= h
            left[k[ok] - h] = h
        after.append(left)
    out = np.empty(n, np.int8)
    out[order] = np.where((after[0] <= ahead) & (after[0] <= after[1]), after[0], -1)
    return out


def spans(left):
    """Which of the five spans of time the bot is told, 0 to 4, from the rows until the touch. -1 = none."""
    left = np.asarray(left)
    return np.where(left < 0, -1, np.searchsorted(ENDS, left, side="right"))


def tell(obs, span):
    """A copy of obs [n, 234] that says in which of the five spans the next touch comes, span [n], -1 = none.

    All six inputs of clock, score and kick-off are written in every row, zeros as well."""
    x = obs.clone() if torch.is_tensor(obs) else np.array(obs)
    for k, i in enumerate(INPUTS):
        x[:, i] = span == k
    x[:, KICK_OFF] = 0
    return x


class TouchNet(ErrandNet):
    """Odds that this car won't touch the ball next within 2 seconds, or that it does in each of the five spans."""

    def __init__(self):
        super().__init__()
        self.net[-1] = nn.Linear(self.net[-1].in_features, 6)

    @classmethod
    def load(cls, path=WEIGHTS):
        return super().load(path)


class Touches:
    """Decides in play when to go for the ball. Remembers one plan per game, so use one per bot."""

    def __init__(self, net=None, start=.5, drop=.25, fair=.4, device="cpu"):
        """start: odds of any touch at which the bot is told, until they fall under `drop` or a kick-off comes.
        fair: it is told the earliest span with at least this share of the likeliest one's odds."""
        self.net = (net or TouchNet.load()).to(device)
        self.start, self.drop, self.fair, self.device, self.on = start, drop, fair, device, None

    @torch.inference_mode()
    def __call__(self, obs, restarted):
        """obs [n, 234] (array or tensor), restarted [n]: a kick-off is about to start. Returns spans [n], -1 = none."""
        x = torch.as_tensor(obs, device=self.device).float()
        restarted = torch.as_tensor(restarted, device=self.device).bool()
        odds = self.net(x).softmax(1)
        if self.on is None or len(self.on) != len(x):
            self.on = torch.zeros(len(x), dtype=torch.bool, device=self.device)
        self.on = ~restarted & (1 - odds[:, 0] > torch.where(self.on, self.drop, self.start))
        when = odds[:, 1:]
        first = (when >= self.fair * when.max(1, keepdim=True).values).float().argmax(1)
        span = torch.where(self.on, first, -1)
        return span if torch.is_tensor(obs) else span.cpu().numpy()
