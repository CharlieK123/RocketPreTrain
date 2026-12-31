"""Shooting practice: a finished bot takes people's shots on target again in the simulator, and learns the moves that send the ball in.

With the ball at its car and the goal open, a copy of people shoots as often as they do, but far fewer of its shots are on
target. Its approach is always a little off, and no row of the shards shows what to do about that.

A shot is a player's touch after which the ball flies into the goal if nobody touches it again. The bot takes the player's
place up to 20 rows before it, TRIES times side by side, and each try draws its own moves until it has hit the ball. The
other car drives as it did in the game, and so does the ball until the bot touches it. A try is good if its ball goes in
as well, about as soon as the player's did.

Whole good tries would be a poor lesson: most of their moves had nothing to do with it. So a small network, the judge,
learns from all tries how likely a good end is from what the bot sees. A move is worth as much as that chance grows with
it, and the best KEEP of all moves of all tries are what the bot learns. The judge isn't part of the bot.

In the lab, small bots that learned from such rows, with the rest of their play held, won 0.9 goals in five minutes
against the ones they came from. With whole good tries they won nothing, and also not with a judge that only said
something about shots it had not learned from: it is there to sort these tries, not to know others.

    seen, moves = lessons(checkpoint, folders, rows, device, workers)      # practice.py mixes them into its batches
"""
import time

import numpy as np

import reenact
from reenact import DEMO, FLIPPING, JUMPING, TICKS, TRIES, Moments, bodies

BACK = 5, 20  # a try begins so many rows before the player's touch
LATE = 6  # so many rows later than the player the bot may hit the ball, and its ball may be in
AGAIN = 3  # rows after its touch in which the bot may touch the ball once more
AFTER = 2  # rows after a touch the ball of a recording surely flies to where the player has sent it
FLIGHT = 52  # rows in which a ball has to be in
GOAL = 5215.5  # units. From there the ball counts
PART = 480  # shots of one shard, before a process goes on to another one
KEEP = .3  # of all moves are learned, those that the chance grew most with
AHEAD = .7  # how much of what the next move gains counts for a move too, of the one after it the square of that, and so on
WIDTH, BATCH, PASSES, RATE = 384, 2048, 2.3, 2e-3  # of the judge and its training


def way_in(arena, limit=FLIGHT):
    """After how many rows the ball is in the goal that the bot shoots at if nobody touches it any more, or -1."""
    for k, ball in enumerate(arena.get_ball_prediction(limit + 1, TICKS)):
        if ball.pos.y > GOAL:
            return k
    return -1


class Shots(Moments):
    """The players' shots on target in a shard's best plays. A shot can be a few touches in a row, from `first` to `last`."""

    def __init__(self, folder, arena):
        super().__init__(folder)
        import RocketSim as rs

        rows = np.arange(len(self.end))
        begin = np.maximum.accumulate(np.where(np.r_[True, self.end[1:] != self.end[:-1]], rows, 0))  # of each row's stretch
        hit = np.flatnonzero(self.left == 0)
        new = np.r_[True, (np.diff(hit) > AGAIN) | (np.diff(begin[hit]) != 0)]
        first, last = hit[new], hit[np.r_[new[1:], True]]
        first, last = (v[last + AFTER < self.end[last]] for v in (first, last))
        soon = np.full(len(last), -1)  # rows from AFTER the last touch until the ball is in
        for k, ball in enumerate(bodies(self.rows(last + AFTER))[1].tolist()):
            if ball[4] > 0:
                state = rs.BallState()
                state.pos, state.vel, state.ang_vel = rs.Vec(*ball[:3]), rs.Vec(*ball[3:6]), rs.Vec(*ball[6:])
                arena.ball.set_state(state)
                soon[k] = way_in(arena)
        self.first, self.last, self.soon = (v[soon >= 0] for v in (first, last, soon))
        self.room = self.first - np.maximum(begin[self.first], self.touch[self.first - 1] + 1)  # rows before it without a touch of the player

    def deal(self, count, rng):
        """So many shots, each once before any comes again, and how many rows before the touch the tries begin."""
        some = np.flatnonzero(self.room >= BACK[0])
        which = np.concatenate([rng.permutation(some) for _ in range(-(-count // max(len(some), 1)))])[:count] if len(some) else some
        back = np.minimum(rng.integers(BACK[0], BACK[1] + 1, len(which)), self.room[which])
        flags = self.rows(self.first[which] - back)
        fine = (flags[:, JUMPING] < .5) & (flags[:, FLIPPING] < .5)  # how long a jump has lasted isn't in a row
        which, back = which[fine], back[fine]
        order = np.argsort(back, kind="stable")  # shots with about as many rows to go run side by side
        return which[order], back[order]


def shoot(field, shots, which, back, ask, rng):
    """These shots, TRIES times each. Returns what the bot saw [n, 98], pressed [n] and was told of tanks [n], try after try,
    the number of rows of each try, up to its last touch, and whether it was good."""
    first, last, count = shots.first[which], shots.last[which], len(which)
    n, begin, shot = count * TRIES, first - back, np.repeat(np.arange(count), TRIES)
    until, there = last - begin + LATE, last - begin + AFTER + shots.soon[which] + LATE  # rows in which a try may hit the ball, and its ball has to be in
    x = shots.rows(begin)
    cars, balls = bodies(x)
    field.begin(np.arange(n).reshape(-1, TRIES), cars[:, 0], balls, x[:, 64:] * field.view.cooldown, rng.uniform(.2, .8, count))
    most = int(until.max())
    seen, pressed, told = np.zeros((n, most, 98), np.float32), np.zeros((n, most), np.int64), np.zeros((n, most), np.int64)
    played, touch, good = np.zeros((n, most), bool), np.full(n, -1), np.zeros(n, bool)
    for k in range(most):
        who = np.flatnonzero((k < until[shot]) & ((touch < 0) | (k <= touch + AGAIN)) & (field.car[:n, DEMO] < .5))
        if not len(who):
            break
        row = np.minimum(begin + k, last + AFTER)
        cars, balls = bodies(shots.rows(row))
        field.place(who, cars[:, 1], shot[who], balls, ((touch < 0) & (k <= back[shot]))[who])
        seen[who, k], told[who, k], played[who, k] = field.see(who, cars[shot[who], 1]), shots.tank[row[shot[who]]], True
        pressed[who, k] = ask(seen[who, k], told[who, k], 1)
        field.step(who, pressed[who, k])
        for i in who[field.touched[who]].tolist():
            way = way_in(field.arenas[i])
            touch[i], good[i] = k, 0 <= way <= there[shot[i]] - k - 1
    played &= (touch[:, None] < 0) | (np.arange(most) <= touch[:, None])
    return seen[played], pressed[played], told[played], played.sum(1), good


def play(folder, count, seed, field, ask):
    """A process's part of the work: so many shots of one shard."""
    rng, side = np.random.default_rng(seed), len(field.arenas) // TRIES
    shots = Shots(folder, field.arenas[0])
    which, back = shots.deal(count, rng)
    tries = [shoot(field, shots, which[k:k + side], back[k:k + side], ask, rng) for k in range(0, len(which), side)]
    none = np.empty((0, 98), np.float32), *(np.empty(0, np.int64) for _ in range(3)), np.empty(0, bool)
    x, move, tank, rows, good = (np.concatenate(v) for v in zip(none, *tries))
    return x.astype(np.float16), move.astype(np.int16), tank.astype(np.int8), rows, good


def gains(chance, rows, good):
    """What the chance of a good end gains with each move, and with the moves after it. chance: the judge's, for the rows of
    all tries one after the other, rows: how many each try has, good: how it ended."""
    last = np.cumsum(rows) - 1
    then = np.r_[chance[1:], 0]
    then[last] = good
    gain, left = then - chance, np.repeat(last, rows) - np.arange(len(chance))
    for k in range(1, rows.max()):
        now = np.flatnonzero(left == k)
        gain[now] += AHEAD * gain[now + 1]
    return gain


def judged(x, rows, good, device, seed):
    """The judge's chance of a good end for each row of all tries. x [n, 98]."""
    import math
    import torch
    from model.light import UNSEEN, Light

    torch.manual_seed(seed)
    x, end = torch.from_numpy(x[:, :64]).to(device), torch.from_numpy(np.repeat(good, rows).astype(np.float32)).to(device)
    judge = Light(WIDTH, 1, [*UNSEEN, *range(64, 234)]).to(device)  # it doesn't need the pads

    def look(some):
        return torch.nn.functional.pad(some.float(), (0, 170))

    judge.scale_to(look(x[torch.randint(len(x), (20_000,), device=device)]))
    steps = max(1, round(PASSES * len(x) / BATCH))
    optimiser = torch.optim.AdamW(judge.parameters(), RATE, weight_decay=.01)
    falling = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda k: min(1, (k + 1) / 50) * (1 + math.cos(math.pi * k / steps)) / 2)
    total = torch.zeros((), device=device)
    for _ in range(steps):
        now = torch.randint(len(x), (BATCH,), device=device)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(judge(look(x[now]))[:, 0], end[now])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        falling.step()
        total += loss.detach()
    base = end.mean().clamp(1e-6, 1 - 1e-6)
    print(f"  The judge's loss over its training {total.item() / steps:.3f}, {-(base * base.log() + (1 - base) * (1 - base).log()).item():.3f} without looking", flush=True)
    with torch.inference_mode():
        return torch.cat([judge(look(part)).sigmoid()[:, 0] for part in x.split(65536)]).cpu().numpy()


def lessons(checkpoint, folders, shots, device="cuda", workers=4, seed=67, moments=reenact.MOMENTS):
    """The bot of this checkpoint takes so many shots from these prepared shards.
    Returns the rows to learn from: what it saw [n, 98], as every_play keeps it and with its tank told, and its moves [n]."""
    from every_play import KEPT

    count, start = -(-shots // PART), time.monotonic()
    order = np.random.default_rng(seed).permutation(len(folders))
    todo = [(folders[order[k % len(order)]], min(PART, shots - k * PART), [seed, k]) for k in range(count)]
    driver, parts = reenact.Driver(checkpoint, device, seed), []
    for part in reenact.together(driver, play, todo, workers, moments):
        parts.append(part)
        if len(parts) % 5 == 0 or len(parts) == count:
            good = np.concatenate([p[4] for p in parts])
            print(f"  {len(good) // TRIES:,} of {shots:,} shots, {good.mean():.0%} of the tries go in as soon as the player's ({time.monotonic() - start:,.0f} s)", flush=True)
    x, move, tank, rows, good = (np.concatenate(v) for v in zip(*parts))
    parts.clear()
    if not good.any():
        raise ValueError("not a single try went in, so there is nothing to learn")
    gain = gains(judged(x, rows, good, device, seed), rows, good)
    best = np.sort(np.argsort(-gain)[:round(KEEP * len(gain))])
    print(f"  {len(best):,} of {len(gain):,} moves are the lesson. The chance grew by {gain[best].mean():.2f} with them ({time.monotonic() - start:,.0f} s)", flush=True)
    seen = [driver.told(x[some].astype(np.float32), tank[some].astype(np.int64))[:, KEPT].cpu().numpy().astype(np.float16) for some in np.array_split(best, -(-len(best) // 65536))]
    return np.concatenate(seen), move[best]
