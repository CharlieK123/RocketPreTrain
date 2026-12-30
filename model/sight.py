"""What a network sees besides the row: where the ball is going, and the same moment seen from the field.

A row says where everything is right now, seen from the car. A driver also looks at where the ball will be, and at how
cars, ball and goals stand to each other. All of that follows from the row, but only as products of many inputs, and
a network needs a lot of games to learn those. So 135 such numbers are worked out here, with the ball's own physics
and plain geometry. Rows, labels and prepared shards stay as they are.

Close to the ball a few units decide, and in a row, where places are divided by 5,120, those hardly show. So on request
(fine) both cars and the ball also bring their places and speeds magnified, another 111 numbers.

Each of the five tokens gets its share of these numbers. Sight.for_tokens says who gets what in the networks that know what each
token is (model/entity.py).

None of it says what to do. That is still learned from people only.
"""
import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.light import direction, magnified

FIELD = 4096., 6000., 2044.  # the own car's place in a row is divided by these
FAR, FAST = 5120., 2300.  # and the other places and speeds by these
GOAL = 0., 5120., 321.  # the other side's goal. The own one is at -5120
TIMES = .25, .5, 1., 1.5, 2.  # seconds ahead
RADIUS = 93.  # of the ball
GRAVITY = 650.
BOUNCE = .6  # of its speed that it keeps
SIZE = 135
FINE = 51, 30, 30  # what own car, other car and ball bring once more, magnified
PATH = 5 * 3 * len(TIMES), 2 * len(TIMES)  # the first of the 135 are on the ball's path: five kinds of place for each time, and two distances
PADS = 34


@functools.lru_cache(None)
def constant(values, like, device):
    """These numbers as a tensor that stays on the device. Bringing them there for every batch takes time, and a recorded
    CUDA graph can't do it. like: the type."""
    with torch.inference_mode(False):
        return torch.tensor(values, dtype=like, device=device)


def heights(z, speed, t):
    """How high the ball is after t [n, k] seconds: free fall, every bounce off the floor, and one off the ceiling."""
    high = (z - RADIUS).clamp_min(0)
    landing = torch.sqrt(speed ** 2 + 2 * GRAVITY * high)  # how fast it meets the floor for the first time
    first = (speed + landing) / GRAVITY  # and when
    up, left = BOUNCE * landing, (t - first).clamp_min(0)
    hopping = (2 * up / GRAVITY / (1 - BOUNCE)).clamp_min(1e-3)  # all hops together, each .6 as long as the one before
    share = BOUNCE ** torch.floor(torch.log((1 - left / hopping).clamp_min(1e-4)) / math.log(BOUNCE))
    since = left - hopping * (1 - share)
    hop = (up * share * since - GRAVITY / 2 * since ** 2) * (up * share > 40)  # slower ones it rolls
    out = torch.where(t < first, high + speed * t - GRAVITY / 2 * t ** 2, hop.clamp_min(0)) + RADIUS
    top = FIELD[2] - RADIUS
    return torch.where(out > top, top - BOUNCE * (out - top), out).clamp_min(RADIUS)


def roll_on(place, speed, times=TIMES):
    """Where the ball will be if nobody touches it [n, times, 3]. place and speed on the field [n, 3].

    Gravity, a little air drag, and bounces off floor, ceiling, walls and corners. Into a goal it just flies on. No
    stepping, so it costs next to nothing. On real rows where nobody touches the ball, half of the forecasts are within
    131 units after a second, as with small steps (130). If it flew straight on: 363.
    """
    t = constant(tuple(times), place.dtype, place.device)[None]
    slowed = t - .015 * t ** 2
    (x, y, z), (to_side, to_end, up) = place.split(1, 1), speed.split(1, 1)
    side, end = 4096 - RADIUS, 5120 - RADIUS
    at_end = ((end * to_end.sign() - y) / torch.where(to_end.abs() < 1, torch.ones_like(y), to_end)).clamp(0, 9)
    high = heights(z, up, torch.cat([t.expand(len(place), -1), at_end], 1))
    goal = ((x + to_side * at_end).abs() < 893 - RADIUS) & (high[:, -1:] < 643 - RADIUS)
    x, y = x + to_side * slowed, y + to_end * slowed
    inside = ~(goal & (y.abs() > end))
    x = x - (1 + BOUNCE) * x.sign() * (x.abs() - side).clamp_min(0) * inside
    y = y - (1 + BOUNCE) * y.sign() * (y.abs() - end).clamp_min(0) * inside
    corner = (1 + BOUNCE) / 2 * (x.abs() + y.abs() - (8064 - RADIUS * 1.4142)).clamp_min(0) * inside
    return torch.stack([x - x.sign() * corner, y - y.sign() * corner, high[:, :-1]], 2)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-3)


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def distance(v):
    return torch.log(v.norm(dim=-1, keepdim=True) / FAR + .01)


def sights(x):
    """The 135 numbers of rows [n, 234]."""
    nose, roof = x[:, 9:12], x[:, 12:15]
    axes = torch.stack([nose, torch.linalg.cross(roof, nose), roof], 1)  # ahead, right, up on the field

    def on_field(v):
        return torch.einsum("nij,ni->nj", axes, v)

    def from_car(v):
        return torch.einsum("nij,ntj->nti", axes, v)

    field, times, goal = (constant(v, x.dtype, x.device) for v in (FIELD, TIMES, GOAL))
    here = 1 - x[:, 46:47]  # 0 while the other car is demolished
    me, my_speed = x[:, :3] * field, on_field(x[:, 3:6]) * FAST
    other, its_speed = me + on_field(x[:, 26:29]) * FAR, my_speed + on_field(x[:, 29:32]) * FAST
    ball, ball_speed = me + on_field(x[:, 48:51]) * FAR, my_speed + on_field(x[:, 51:54]) * FAST

    # The ball a moment later, seen from where the car would then be if it just carried on
    path, later = roll_on(ball, ball_speed), times[None, :, None]

    def carried_on(place, speed, wheels):
        there = place[:, None] + speed[:, None] * later
        height = there[..., 2:] - GRAVITY / 2 * later ** 2 * (wheels[:, None, None] < .5)
        return torch.cat([there[..., :2], height.clamp(17, FIELD[2])], 2)

    miss, other_miss = path - carried_on(me, my_speed, x[:, 16]), path - carried_on(other, its_speed, x[:, 42])
    m = (from_car(miss) / FAR).flatten(1)
    ahead = [m, torch.tanh(4 * m), torch.tanh(16 * m), torch.tanh(64 * m), (from_car(path - me[:, None]) / FAR).flatten(1),
             distance(miss)[..., 0], distance(other_miss)[..., 0] * here]

    # The moment seen from the field, and from a car that stands level
    home = constant((GOAL[0], -GOAL[1], GOAL[2]), x.dtype, x.device)
    to_ball, to_goal, to_home, its_way = unit(ball - me), unit(goal - ball), unit(home - ball), unit(ball - other)
    flat = unit(F.pad(nose[:, :2], (0, 1)) + 1e-6)
    side = torch.stack([-flat[:, 1], flat[:, 0], torch.zeros_like(flat[:, 0])], 1)

    def level(v):
        return torch.cat([dot(v, flat), dot(v, side), v[:, 2:]], 1)

    moment = [my_speed / FAST, ball / field, ball_speed / FAST, other / field * here,
              its_speed / FAST * here, on_field(x[:, 35:38]),
              distance(ball - me), distance(ball - other) * here, distance(other - me) * here, distance(ball - goal),
              distance(ball - home), distance(me - home), distance(other - goal) * here,
              to_ball, to_goal, to_home, dot(to_ball, to_goal), dot(its_way, to_home) * here, dot(unit(my_speed), to_ball),
              dot(my_speed - ball_speed, to_ball) / FAST, dot(its_speed - ball_speed, its_way) / FAST * here,
              (me - ball)[:, 1:2] / 1000, (other - ball)[:, 1:2] / 1000 * here,
              level(ball - me) / FAR, level(ball_speed - my_speed) / FAST, level(other - me) / FAR * here]
    return torch.cat(ahead + moment, 1)


def closer(x):
    """The 111 numbers of rows [n, 234]: places and speeds of own car with both goals, other car and ball, 4, 16 and 64
    times as large (with tanh, so far things don't grow), and goals, other car and ball as directions."""
    own, other, ball = torch.cat([x[:, :9], x[:, 20:26]], 1), x[:, 26:35], x[:, 48:57]
    return torch.cat([magnified(own), direction(x[:, 20:23]), direction(x[:, 23:26]),
                      magnified(other), direction(other[:, :3]), magnified(ball), direction(ball[:, :3])], 1)


def look_at(pads):
    """What it takes to steer to each pad, from the 170 numbers of a row that tell of all of them: 15 for each [n, 510]."""
    pads = pads.reshape(len(pads), PADS, -1)
    place = pads[..., 2:]
    far = place.norm(dim=-1, keepdim=True)
    return torch.cat([pads, torch.tanh(4 * place), torch.tanh(16 * place), place / far.clamp_min(1e-4), torch.log(far + .01)], -1).flatten(1)


def sizes_for(path="cars"):
    """How many numbers Sight.for_tokens gives to own car, other car, ball, game and pads."""
    own, other, ball = {"cars": (sum(PATH) - len(TIMES), len(TIMES), 0), "ball": (0, 0, sum(PATH)), "tokens": (0, 0, 0)}[path]
    return 26 + FINE[0] + own, 22 + FINE[1] + other, 9 + FINE[2] + ball, 7 + SIZE - sum(PATH), 15 * PADS


class Sight(nn.Module):
    """The row and the numbers above, each with mean 0 and spread 1 over the training rows [n, 369], or [n, 480] with fine.

    An input that is always 0 in training has no spread, so it must be 0 in play as well.
    """

    def __init__(self, fine=False):
        super().__init__()
        self.fine = fine
        size = 234 + SIZE + fine * sum(FINE)
        self.register_buffer("mu", torch.zeros(size))
        self.register_buffer("sd", torch.ones(size))

    def seen(self, rows):
        return torch.cat([rows, sights(rows), closer(rows)] if self.fine else [rows, sights(rows)], 1)

    @torch.no_grad()
    def scale_to(self, rows):
        """Call it once, before training, with some training rows [n, 234]."""
        x = self.seen(rows.float())
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(1e-2))
        return self

    @torch.no_grad()
    def forward(self, rows):
        with torch.autocast(rows.device.type, enabled=False):  # half precision is too coarse for places
            return (self.seen(rows.float()) - self.mu) / self.sd

    def for_tokens(self, rows, path="cars"):
        """What each of the five tokens gets to see, with fine: own car, other car, ball, game and pads. And the 85 numbers on the ball's path,
        if nobody gets them.

        path: who gets those. "cars": each car by how much it would miss the ball, the own one also from which side. Or "ball". With "tokens"
        nobody does. The pads bring 15 numbers for each pad (look_at)."""
        own, other, ball, game, _, places, distances, moment, *closer = self(rows).split((26, 22, 9, 7, 170, *PATH, SIZE - sum(PATH), *FINE), 1)
        own, other, ball = (torch.cat(pair, 1) for pair in zip((own, other, ball), closer))
        with torch.no_grad(), torch.autocast(rows.device.type, enabled=False):  # as in forward
            pads = look_at(rows[:, 64:].float())
        if path == "cars":
            own, other = torch.cat((own, places, distances[:, :len(TIMES)]), 1), torch.cat((other, distances[:, len(TIMES):]), 1)
        elif path == "ball":
            ball = torch.cat((ball, places, distances), 1)
        return (own, other, ball, torch.cat((game, moment), 1), pads), (places, distances) if path == "tokens" else None
