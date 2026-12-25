"""model/light.py with a look back at the rows before this one, as in a Decision Transformer.

In each block of a causal transformer a row sees the last `back` rows of the game, itself included, so two blocks reach
back 2 * (back - 1) rows. What comes out joins the light network after its first layer. The outcome that the bot is asked for is an input of the row itself (every_play.HOW_GOOD).

A bot that sees its own car's past can read its own last inputs off it, and then it goes on doing whatever it did
last. In small tests that cost more goals than the history gave. So unless own=True the history only holds the ball
and the other car, and where they are on the field instead of as seen from the car.

Training: pieces of games, forward(own, other, ball, env, pads, stretch) with stretch [pieces, rows], a number per row.
Rows only look back at rows with the same number. The other inputs are [pieces * rows, ...].
Play: for_a_match() gives a player that remembers each game by itself and starts afresh at a kick-off.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.light import Light

PLACE = 4096 / 5120, 6000 / 5120, 2044 / 5120  # inputs 0 to 2 in units of 5,120 uu, like all other places
BALL, OTHER, DEMOLISHED, HIT = 48, 26, 46, 59  # of the 234 inputs
JUMP = .1  # a car that is so much further on after one row, 512 uu, has been put there


def on_the_field(x):
    """[n, 52] the ball and the other car by their places and speeds on the field, from rows [n, 234]."""
    ahead, up = x[:, 9:12], x[:, 12:15]
    axes = torch.stack([ahead, torch.linalg.cross(up, ahead), up], 1)

    def turned(v):
        return torch.einsum("nij,ni->nj", axes, v)

    me, speed, there = x[:, :3] * x.new_tensor(PLACE), x[:, 3:6], 1 - x[:, DEMOLISHED:DEMOLISHED + 1]
    motion = torch.cat([turned(x[:, BALL:BALL + 3]) + me, turned(x[:, BALL + 3:BALL + 6] + speed),
                        (turned(x[:, OTHER:OTHER + 3]) + me) * there, turned(x[:, OTHER + 3:OTHER + 6] + speed) * there], 1)
    turning, its_ahead, its_up = (turned(x[:, OTHER + k:OTHER + k + 3]) * there for k in (6, 9, 12))
    return torch.cat([motion, torch.tanh(4 * motion), torch.tanh(16 * motion), turning, its_ahead, its_up,
                      x[:, OTHER + 15:DEMOLISHED + 2], x[:, HIT:HIT + 1]], 1)


def rotated(q, at):
    """Rotary places, so that only the distance in time counts. q [pieces, heads, rows, size], at [rows]."""
    half = q.shape[-1] // 2
    angle = at[:, None].float() * torch.exp(-torch.arange(half, device=q.device) * (math.log(1000) / half))
    cos, sin = angle.cos().to(q.dtype), angle.sin().to(q.dtype)
    a, b = q[..., :half], q[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class LookBack(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, at, seen, before=None):
        """before: keys and values of earlier rows. Returns those of all rows too."""
        n, rows, dim = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, rows, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k = rotated(q, at), rotated(k, at)
        if before is not None:
            k, v = torch.cat([before[0].to(k), k], 2), torch.cat([before[1].to(v), v], 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=seen)
        x = x + self.out(y.transpose(1, 2).reshape(n, rows, dim))
        return x + self.ff(self.norm2(x)), (k, v)


class History(nn.Module):
    def __init__(self, width=1024, dim=256, blocks=2, back=32, own=False, heads=4, action_space=279):
        super().__init__()
        self.register_buffer("back", torch.tensor(back))
        light = Light(width, action_space, unseen=())  # what it isn't meant to see is hidden in the rows
        self.own, self.heads, self.dim = own, heads, dim
        self.enter = nn.Linear(len(light.mu) if own else on_the_field(torch.zeros(1, 234)).shape[1], dim)
        self.blocks = nn.ModuleList(LookBack(dim, heads) for _ in range(blocks))
        self.norm, self.join = nn.LayerNorm(dim), nn.Linear(dim, width, bias=False)
        nn.init.zeros_(self.join.weight)  # it starts as the light network
        self.light = light  # last, because the number of moves is read off the last weights of a checkpoint

    def scale_to(self, rows):
        self.light.scale_to(rows)
        return self

    def look(self, x, n, at, seen, before=None):
        """Logits of rows [n * rows, 234], and keys and values per block. seen: who may look at whom, [n, 1, rows, all]."""
        with torch.autocast(x.device.type, enabled=False):  # 64 times a rounding error would show
            x = x.float()
            row = (self.light.features(x) - self.light.mu) / self.light.sd
            past = row if self.own else on_the_field(x)
        h, kept = self.enter(past).view(n, len(x) // n, -1), []
        for i, block in enumerate(self.blocks):
            h, both = block(h, at, seen, before[i] if before else None)
            kept.append(both)
        first, *rest = self.light.net
        y = first(row) + self.join(self.norm(h)).flatten(0, 1)
        for layer in rest:
            y = layer(y)
        return y, kept

    def forward(self, *inputs):
        *objects, stretch = inputs
        n, rows = stretch.shape
        at = torch.arange(rows, device=stretch.device)
        ago = at[:, None] - at
        seen = (ago >= 0) & (ago < self.back) & (stretch[:, :, None] == stretch[:, None, :])
        return self.look(torch.cat(objects, -1), n, at, seen[:, None])[0]

    def for_a_match(self):
        return Remembering(self)


class Remembering:
    """Plays a History, always the same games in the same order, a row of each at a time."""

    def __init__(self, model):
        self.model, self.seen = model, None

    @torch.inference_mode()
    def __call__(self, *objects):
        x, m = torch.cat(objects, -1), self.model
        n, back = len(x), int(m.back)
        if self.seen is None or len(self.seen) != n:
            self.seen, self.time, self.place = x.new_zeros((n, back - 1), dtype=torch.bool), 0, x[:, :3].clone()
            nothing = x.new_zeros((n, m.heads, back - 1, m.dim // m.heads))
            self.before = [(nothing, nothing)] * len(m.blocks)
        still = (x[:, 3:6].abs().amax(1) < 1e-3) & (x[:, 51:54].abs().amax(1) < 1e-3)
        kick_off = still & (x[:, 0].abs() < .55) & (x[:, 1].abs() > .3)  # as in calm.restarted
        moved = ((x[:, :3] - self.place) * x.new_tensor(PLACE)).norm(dim=1) > JUMP  # a kick-off, or back after a demolition
        self.seen[kick_off | moved] = False
        seen = torch.cat([self.seen, self.seen.new_ones(n, 1)], 1)
        logits, kept = m.look(x, n, torch.full((1,), self.time, device=x.device), seen[:, None, None], self.before)
        self.before = [(k[:, :, 1:], v[:, :, 1:]) for k, v in kept]
        self.seen, self.place, self.time = seen[:, 1:], x[:, :3].clone(), self.time + 1
        return logits


def like(weights):
    """An untrained History of the size of these weights."""
    dim, size = weights["enter.weight"].shape
    return History(len(weights["light.net.0.weight"]), dim, len({k.split(".")[1] for k in weights if k.startswith("blocks.")}),
                   int(weights["back"]), own=size == len(weights["light.mu"]), action_space=len(weights["light.net.9.weight"]))
