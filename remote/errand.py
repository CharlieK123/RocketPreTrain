"""Tell a copy of people when the person is on the way to a full boost tank, and let it go there in play.

Going for boost is a plan. A row shows where the car is, not that it has set off for a tank three
seconds away, so a plain copy hardly ever gets there: 6 full tanks in 5 minutes, people 20.

Training: `labels` marks the 3 seconds before every full tank a person picks up, and which of the six
it is. `tell` writes the way to that tank into inputs 6 and 7, which have to be free: hide the bot's own
turn rate (inputs 6 to 8) everywhere, as in the best-plays recipe.
Play: nobody knows the future there. `Errands` asks a small network, trained on people's rows only, how
likely a person would now be on the way to a tank, keeps to a choice for a while, and `tell` does the rest.

    pads = labels(xy, boost, row, view)          # EVERY row of a shard, before plays are picked
    obs = tell(obs, pads)                        # training rows, before the mirror (it flips them correctly)

    errands = Errands(device=device)             # one per bot and match
    obs = tell(obs, errands(obs, restarted))     # each decision, with inputs 6 to 8 hidden or not
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).with_name("errand_net.pt")
FIELD = 4096., 6000.  # inputs 0 and 1 are the car's place divided by these
BOOST, CONTACT = 15, 16  # of the 234 inputs
FREE = 6, 7, 8  # the bot's own turn rate, hidden from it
CLOCK = 57, 58, 60, 61, 62, 63  # clock, scores and kick-off, unknown to the small network
PADS, SMALL = 64, 28  # first input of the 34 pads; there are 28 small ones
AHEAD = 45  # decisions: 3 seconds


def _pads():
    from bc_loader import IS_BIG, PAD_XY
    big = np.flatnonzero(IS_BIG)
    return big, np.asarray(PAD_XY, np.float32)[big]


def labels(xy, boost, row, view, ahead=AHEAD):
    """For every row the number of the full tank this car picks up within the next `ahead` rows, else -1.

    xy: inputs 0 and 1, boost: input 15, row and view (perspective) as in the prepared targets. Rows may
    come in any order but none may be left out, or a pick-up can't be seen. A stretch ends where the next
    row is missing, as in pick_plays.gains.
    """
    big, place = _pads()
    order = np.lexsort((row, view))
    r, p, b = np.asarray(row)[order], np.asarray(view)[order], np.asarray(boost, np.float32)[order]
    at = np.asarray(xy, np.float32)[order] * np.float32(FIELD)
    n, i = len(r), np.arange(len(r))
    new = np.r_[True, (r[1:] != r[:-1] + 1) | (p[1:] != p[:-1])]
    age = i - np.maximum.accumulate(np.where(new, i, 0))
    # The tank jumps to full by more than a small pad gives, next to a big pad.
    k = np.flatnonzero(~new & (np.r_[0, b[1:] - b[:-1]] > .13) & (b > .985))
    gap = np.minimum(*(np.linalg.norm(at[q][:, None] - place[None], axis=2) for q in (k, k - 1)))
    near = gap.min(1) < 450
    k, pad = k[near], big[gap.argmin(1)[near]]
    out = np.full(n, -1, np.int8)
    for h in range(ahead, 0, -1):  # the next tank wins over a later one
        ok = age[k] >= h
        out[k[ok] - h] = pad[ok]
    result = np.empty_like(out)
    result[order] = out
    return result


def tell(obs, pad):
    """A copy of obs [n, 234] with the way to tank `pad` [n] (-1 = none) in inputs 6 (right) and 7 (ahead).

    Direction as seen from the car, length 1 / (1 + distance / 2,000 units): long means near. Input 8 is 0.
    """
    torchy = torch.is_tensor(obs)
    x = obs.clone() if torchy else np.array(obs)
    k = torch.as_tensor(pad, device=obs.device).long() if torchy else np.asarray(pad).astype(np.int64)
    n = torch.arange(len(x), device=x.device) if torchy else np.arange(len(x))
    j = PADS + 5 * k.clip(0)
    ahead, right = x[n, j + 2], x[n, j + 3]
    ahead, right = (ahead.float(), right.float()) if torchy else (ahead.astype(np.float32), right.astype(np.float32))
    d = (ahead ** 2 + right ** 2 + 1e-8) ** .5
    f = (k >= 0) / (d * (1 + d * 2.56))  # inputs are divided by 5,120 units
    for i, v in zip(FREE, (right * f, ahead * f, 0)):
        x[:, i] = v
    return x


class ErrandNet(nn.Module):
    """Odds that a person would pick up no full tank within 3 seconds, or each of the six."""
    GEOMETRY = [*range(0, 9), *range(20, 35), *range(48, 57)]
    DIRECTIONS = 20, 23, 26, 48  # own goal, their goal, opponent, ball

    def __init__(self, width=512, near_big=3, near_small=4):
        super().__init__()
        self.near = near_big, near_small
        size = 234 + 3 * len(self.GEOMETRY) + 3 * len(self.DIRECTIONS) + 12 * sum(self.near)
        self.register_buffer("mu", torch.zeros(size))
        self.register_buffer("sd", torch.ones(size))
        layers = []
        for i in range(3):
            layers += [nn.Linear(width if i else size, width), nn.LayerNorm(width), nn.GELU()]
        self.net = nn.Sequential(*layers, nn.Linear(width, 7))

    def features(self, x):
        x = x.clone()
        x[:, [*FREE, *CLOCK]] = 0
        g = x[:, self.GEOMETRY]
        parts = [x, torch.tanh(4 * g), torch.tanh(16 * g), torch.tanh(64 * g)]
        for a in self.DIRECTIONS:
            forward, right, up = x[:, a], x[:, a + 1], x[:, a + 2]
            flat = torch.sqrt(forward ** 2 + right ** 2 + 1e-8)
            parts.append(torch.stack([torch.atan2(right, forward) / math.pi,
                                      torch.atan2(up, flat) / (math.pi / 2),
                                      torch.log(torch.sqrt(flat ** 2 + up ** 2) + .01)], 1))
        # The nearest full tanks and small pads, with turning towards them and waiting for them counted in.
        pads = x[:, PADS:].reshape(len(x), 34, 5)
        big, back, place = pads[0, :, 0] > .5, pads[..., 1], pads[..., 2:4]
        far = torch.sqrt((place ** 2).sum(2) + 1e-8) * 5120
        angle = torch.atan2(place[..., 1], place[..., 0])
        wait = (back * (4 + 6 * big.float()) - far / 1600).clamp_min(0)
        cost = far * (1.5 - .5 * torch.cos(angle)) + 1600 * wait
        for which, count in zip((big, ~big), self.near):
            j = torch.nonzero(which)[:, 0]
            j = j[cost[:, j].topk(count, 1, largest=False).indices]
            q = torch.gather(place, 1, j[..., None].expand(-1, -1, 2))
            one = lambda v: torch.gather(v, 1, j)[..., None]
            parts.append(torch.cat([q, torch.tanh(4 * q), torch.tanh(16 * q), torch.tanh(64 * q), one(angle) / math.pi,
                                    torch.log(one(far) / 1000 + .05), one(wait) / 4, one(back)], 2).flatten(1))
        return torch.cat(parts, 1)

    def forward(self, x):
        return self.net((self.features(x.float()) - self.mu) / self.sd)

    @classmethod
    def load(cls, path=WEIGHTS):
        net = cls()
        net.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu", weights_only=True).items()})
        return net.eval()


class Errands:
    """Decides in play when to go for which full tank. Remembers one errand per game, so use one per bot."""

    def __init__(self, net=None, start=.3, drop=.03, longest=AHEAD, device="cpu"):
        """start: odds at which an errand begins (.25 to .6 play alike). It ends when the tank is full, the
        pad is gone, after `longest` decisions, when its odds fall under `drop`, or at a kick-off."""
        self.net = (net or ErrandNet.load()).to(device)
        self.start, self.drop, self.longest, self.device = start, drop, longest, device
        self.big, self.pad = torch.as_tensor(_pads()[0], device=device), None

    @torch.inference_mode()
    def __call__(self, obs, restarted):
        """obs [n, 234] (array or tensor), restarted [n]: a kick-off is about to start. Returns pad numbers [n], -1 = none."""
        x = torch.as_tensor(obs, device=self.device).float()
        restarted = torch.as_tensor(restarted, device=self.device).bool()
        n = torch.arange(len(x), device=self.device)
        odds = self.net(x).softmax(1)[:, 1:]
        if self.pad is None or len(self.pad) != len(x):
            self.pad, self.age = torch.full_like(n, -1), torch.zeros_like(n)
        now = self.pad.clamp_min(0)
        self.age += 1
        gone = x[n, PADS + 5 * self.big[now] + 1] > .02
        over = (x[:, BOOST] > .97) | gone | (self.age > self.longest) | (odds[n, now] < self.drop) | restarted
        self.pad[over] = -1
        best = odds.max(1)
        go = (self.pad < 0) & ~restarted & (best.values > self.start)
        self.pad[go], self.age[go] = best.indices[go], 0
        pad = torch.where(self.pad >= 0, self.big[self.pad.clamp_min(0)], -1)
        return pad if torch.is_tensor(obs) else pad.cpu().numpy()
