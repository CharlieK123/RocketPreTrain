"""A finished bot practises the moments that its own matches were decided in, and a judge says which of its tries is best.

practice.py keeps whole tries because they ended in a goal. That teaches dribbling, but not defending: most rows of a
try had nothing to do with how it ended. So here a try is a third of a second long, and it is judged by where it leads.

First the bot plays matches. Every goal gives one moment to practise, 3 to 6 seconds before it, whoever scored, so most
of what matters is in there without being named. Dribbles decide many matches, so the moments in which the ball has come
to lie on one of the cars are practised as well, by the bot as the one that dribbles and as the one that defends. The
same matches teach a small network how likely each car is to score soon: the judge.

Then the bot goes on from every moment for 6 seconds, and every third of a second in TRIES ways at once. Each draws its
own moves from the bot's own odds, and the other car has the same luck in all of them. After a good second the judge
looks at where they stand. The first rows of the best ones become lessons, where they are clearly better than the mean,
and the best one goes on. In half of the plays any one goes on instead, or the bot would only practise in places that it
doesn't get into by itself.

    rows = lessons(bots, name, others, device, workers)      # practice.py mixes them into its batches

No rule picks a move, and the judge isn't there in a match. The processes only simulate. Both bots and the judge run
once, in the program that calls this.
"""
import multiprocessing
import sys
import time
import traceback
from collections import deque
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import RocketSim as rs

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent)) if p not in sys.path]
import bc_loader as L  # noqa: E402
import reenact  # noqa: E402
from model.observation import Ball, Car  # noqa: E402
from calm import carrying, pushing  # noqa: E402
from clean_shards import REAL  # noqa: E402
from reenact import BACK, BOOST, DEMO, DOWN, PLACE, TICKS  # noqa: E402

TRIES, AHEAD, GO = 16, 18, 5  # tries side by side, rows until they are judged, and rows after which the next ones begin
BEST, CLEAR = 4, .02  # tries that become lessons, if they stand so much better than the mean, in chances to score
BEFORE = 45, 90  # rows before a goal at which practice begins
MOMENTS = {"goals": 1500, "own dribbles": 1000, "their dribbles": 1000}  # that all processes practise together
LYING, APART = 4, 4  # the ball has to lie there for so many rows, and to be gone for so many before it counts as the next time
SECONDS = 6
AWAY, NEAR, REST = 15, 500, (.6, .25)  # rows of its other play: so long after the last dribble, and the share kept of those near the ball and of the others
ANY = .5  # share of the plays that go on from any try, not from the best
HALF = 52.5  # rows after which a goal is worth half
HEAT = .5  # the temperature at which moves are drawn, and have to be learned
EVERY = 5  # the judge learns from every fifth row of a match
MATCHES, ROWS = 512, 900  # side by side in a process, and how long
STEPS, BATCH, RATE = 3000, 4096, 1e-3  # of the judge's training
IN = 5215.5  # a ball so far from the middle line is in the goal, as in rlgym
TURN = np.r_[np.tile([-1, -1, 1], 6), np.ones(8)].astype(np.float32)  # the field turned by half, for a car's 26 numbers


def worth(rows):
    """What a goal that comes after so many rows counts now."""
    return .5 ** (np.asarray(rows) / HALF)


def controls(table):
    """The moves of a table as the simulator wants them."""
    out = []
    for throttle, steer, pitch, yaw, roll, jump, boost, slide in table.tolist():
        u = rs.CarControls()
        u.throttle, u.steer, u.pitch, u.yaw, u.roll = throttle, steer, pitch, yaw, roll
        u.jump, u.boost, u.handbrake = jump > .5, boost > .5, slide > .5
        out.append(u)
    return out


def numbers(s):
    """A car's 26 numbers, as reenact.py lists them, from what the simulator says."""
    ahead, right, up = s.rot_mat.as_tuple()
    return (*s.pos.as_tuple(), *s.vel.as_tuple(), *s.ang_vel.as_tuple(), *ahead, *right, *up, s.boost, sum(s.wheels_with_contact) >= 3,
            not s.has_double_jumped and not s.has_flipped and s.air_time_since_jump < rs.RLConst.DOUBLEJUMP_MAX_DELAY, s.is_jumping,
            s.has_flipped and s.flip_time < rs.RLConst.FLIP_TORQUE_TIME, s.is_demoed, s.demo_respawn_timer, 0.)


class Duels(reenact.Field):
    """So many matches side by side, both cars driven by bots. The first bot has the blue car, which attacks towards +y."""

    def __init__(self, count, tables):
        super().__init__(count, tables[0])
        self.count, self.moves = count, [controls(table) for table in tables]
        self.theirs = np.zeros((count, 26), np.float32)
        self.hit, self.goal = np.zeros(count, bool), np.zeros(count, np.int64)  # goal: 1 if blue has just scored, -1 if orange
        self.left = np.zeros(count, np.float32)  # seconds on the clock. The score stays at 0-0
        self.pressed = np.full(count, -1)  # the orange car's last move since the kick-off, for Nexto

    def _touch(self, arena, car, data):
        self.hit[data] = True

    def kick_off(self, places, rng):
        for i in places:
            self.arenas[i].reset_kickoff(int(rng.integers(1 << 30)))
        self.hit[places], self.pressed[places] = False, -1
        self.left[places] = rng.uniform(30, 300, len(places))
        self.read(places)

    def read(self, places):
        """What the simulator says about these matches, for both cars."""
        if not len(places):  # every try is over
            return
        self.states = list(self.states)  # the lists that snapshot() gave away stay as they are
        cars, balls, rest = [], [], []
        for i in places:
            both, ball = (self.me[i].get_state(), self.other[i].get_state()), self.arenas[i].ball.get_state()
            self.states[i] = (*both, ball)
            cars.append([numbers(s) for s in both])
            balls.append((*ball.pos.as_tuple(), *ball.vel.as_tuple(), *ball.ang_vel.as_tuple()))
            rest.append([p.get_state().cooldown for p in self.pads[i]])
        cars = np.array(cars, np.float32)
        self.car[places], self.theirs[places], self.ball[places], self.rest[places] = cars[:, 0], cars[:, 1], balls, rest

    def step(self, moves, who):
        """Eight ticks of the matches `who`. moves [2, n]: what the blue cars and the orange ones of all matches press."""
        self.goal[:], self.pressed[who] = 0, moves[1, who]
        for i, mine, its in zip(who.tolist(), *moves[:, who].tolist()):
            self.me[i].set_controls(self.moves[0][mine])
            self.other[i].set_controls(self.moves[1][its])
            self.arenas[i].step(TICKS)
        self.left[who] = np.maximum(self.left[who] - self.hit[who] * TICKS / 120, 0)
        self.read(who.tolist())
        way = self.ball[who, 1]
        self.goal[who] = np.sign(way) * (np.abs(way) > IN)

    def snapshot(self):
        """Everything that load() needs, of all matches."""
        return self.states, self.rest.copy(), self.hit.copy(), self.left.copy(), self.pressed.copy()

    @staticmethod
    def only(snapshot, k):
        """What is about one match in a snapshot. It is number 0 in there."""
        return [snapshot[0][k]], *(v[k:k + 1].copy() for v in snapshot[1:])

    def load(self, places, snapshot, source):
        """These matches go on from what those of `source` were like then."""
        states, rest, hit, left, pressed = snapshot
        for i, k in zip(places.tolist(), source.tolist()):
            me, other, ball = states[k]
            self.me[i].set_state(me)
            self.other[i].set_state(other)
            self.arenas[i].ball.set_state(ball)
            self.put_pads(i, rest[k].tolist(), np.flatnonzero(rest[k] != self.rest[i]).tolist())
        self.hit[places], self.left[places], self.pressed[places], self.goal[places] = hit[source], left[source], pressed[source], 0
        self.read(places.tolist())

    def see(self):
        """What the blue cars see and what the orange ones see [2, n, 98], as every_play keeps it."""
        def car(c):
            flags = c[:, DOWN:DOWN + 4].copy()
            flags[:, 1] *= 1 - flags[:, 0]
            v = [c[:, k:k + 3] for k in range(PLACE.start, 18, 3)]
            return Car(*v, c[:, BOOST:BOOST + 1] / 100, flags, c[:, DEMO:DEMO + 1], np.clip(c[:, BACK:BACK + 1] / 3, 0, 1))

        start = ~self.hit & (np.linalg.norm(self.ball[:, :2], axis=1) < 20)
        clock = np.stack([self.left, 0 * self.left, self.hit, 0 * self.left, 0 * self.left, 0 * self.left, start], 1).astype(np.float32)
        out = []
        for me, other, ball, rest in ((self.car, self.theirs, self.ball, self.rest),
                                      (self.theirs * TURN, self.car * TURN, self.ball * TURN[:9], self.rest[:, ::-1])):
            parts = self.view.build_obs(car(me), car(other), Ball(*(ball[:, k:k + 3] for k in (0, 3, 6))), clock, rest / self.view.cooldown)
            out.append(np.concatenate([*parts[:4], parts[4][:, 1::5]], 1))
        return np.stack(out)

    def bare(self):
        """The same matches as they are [n, 96], for Nexto, which sees them in its own way: both cars, the ball, the pads and the orange car's last move."""
        return np.concatenate([self.car, self.theirs, self.ball, self.rest, self.pressed[:, None].astype(np.float32)], 1)


class Lying:
    """The matches in which the ball has just come to lie on a car: for LYING rows running, for the first time since it was gone."""

    def __init__(self, count):
        self.run, self.gone, self.known = np.zeros(count, int), np.full(count, 99), np.zeros(count, bool)

    def __call__(self, x, new):
        on = carrying(x) & ~new
        self.run, self.gone = np.where(on, self.run + 1, 0), np.where(on, 0, self.gone + 1)
        self.known &= (self.gone <= APART) & ~new
        begun = (self.run >= LYING) & ~self.known
        self.known |= begun
        return begun


def matches(duels, ask, rows, rng):
    """So many rows of every match. Returns snapshots {kind: [...]} of the moments to practise, what the bot saw, pressed and was told of in
    the rest of its play, and for the judge what both cars saw [n, 98], what came of it [n, 2], the worth of the next goal for the car and
    against it, and which rows shall only check it [n]."""
    count, every = duels.count, np.arange(duels.count)
    old, begun, fresh = deque(maxlen=BEFORE[1]), np.zeros(count, np.int64), np.ones(count, bool)
    moments, lying = {kind: [] for kind in MOMENTS}, {"own dribbles": Lying(count), "their dribbles": Lying(count)}
    seen, when, goals, rest = [], [], [[] for _ in range(count)], []
    duels.kick_off(every, rng)
    for t in range(rows):
        old.append(duels.snapshot())
        x, some = duels.see(), every[(every + t) % EVERY == 0]
        seen.append(x[:, some].astype(np.float16))
        when.append(np.stack([some, np.full(len(some), t)]))
        for mine, (kind, begins) in zip(x, lying.items()):
            moments[kind] += [duels.only(old[-1], k) for k in np.flatnonzero(begins(mine, fresh))]
        moves, tanks = ask(x, fresh, 1)
        near = np.linalg.norm(x[0, some, 48:51], axis=1) * 5120 < NEAR
        other = some[(lying["own dribbles"].gone[some] > AWAY) & ~pushing(x[0, some]) & (rng.random(len(some)) < np.where(near, *REST))]
        rest.append((x[0, other].astype(np.float16), moves[0, other], tanks[other]))
        duels.step(moves, every)
        fresh = duels.goal != 0
        for k in np.flatnonzero(fresh):
            goals[k].append((t + 1, duels.goal[k]))
            back = rng.integers(BEFORE[0], BEFORE[1] + 1)
            if t + 1 - begun[k] >= back:
                moments["goals"].append(duels.only(old[-back], k))
        begun[fresh] = t + 1
        if fresh.any():
            duels.kick_off(np.flatnonzero(fresh), rng)
    seen, when = np.concatenate(seen, 1), np.concatenate(when, 1)
    came, known = np.zeros((2, when.shape[1], 2), np.float32), rows - when[1] > 4 * HALF  # later goals hardly count
    for k, some in enumerate(goals):
        mine = np.flatnonzero(when[0] == k)
        for t, who in some[::-1]:  # the earlier ones last, because the next goal is what counts
            now = mine[when[1, mine] < t]
            came[:, now] = 0
            came[0, now, int(who < 0)] = came[1, now, int(who > 0)] = worth(t - when[1, now])
            known[now] = True
    rest = [np.concatenate(v) for v in zip(*rest)]
    return moments, rest, seen[:, known].reshape(-1, 98), came[:, known].reshape(-1, 2), np.tile(when[0, known] % 10 == 0, 2)


def drill(duels, ask, judge, moments, rng, seconds=SECONDS):
    """Practises these snapshots, as many side by side as there is room for. Returns what the bot saw [n, 98], its moves [n],
    which full tank it was told of [n], and how the play from each moment ended: 1 goal, -1 goal against it, 0 neither.
    Where the bot stands badly, only the best try is a lesson."""
    groups = duels.count // TRIES
    if groups * TRIES != duels.count:
        raise ValueError(f"{duels.count} matches can't be shared out in tries of {TRIES}")
    places, first = np.arange(duels.count).reshape(groups, TRIES), np.arange(groups) * TRIES
    todo, now_at, busy = list(range(len(moments)))[::-1], np.zeros(groups, np.int64), np.zeros(groups, bool)
    played, free = np.zeros(groups, np.int64), np.zeros(groups, bool)
    kept, ended = [(np.empty((0, 98), np.float32), np.empty(0, np.int64), np.empty(0, np.int64))], np.zeros(len(moments), np.int64)
    while True:
        new = np.flatnonzero(~busy)[:len(todo)]
        for g in new:
            now_at[g] = todo.pop()
            duels.load(places[g], moments[now_at[g]], np.zeros(TRIES, np.int64))
        busy[new], played[new], free[new] = True, 0, rng.random(len(new)) < ANY
        if not busy.any():
            break
        fresh = np.isin(places // TRIES, new).ravel()
        over, stands, length = np.zeros(duels.count, bool), np.zeros(duels.count), np.full(duels.count, GO)
        seen, moves, tanks = [], [], []
        for t in range(AHEAD):
            x = duels.see()
            both, tank = ask(x, fresh & (t == 0), TRIES)
            if t < GO:
                seen.append(x[0])
                moves.append(both[0])
                tanks.append(tank)
            duels.step(both, np.flatnonzero(np.repeat(busy, TRIES) & ~over))
            now = (duels.goal != 0) & ~over
            stands[now], over[now] = duels.goal[now] * worth(t + 1), True
            length[now] = np.minimum(length[now], t + 1)
            if t == GO - 1:
                there, done = duels.snapshot(), np.where(over, np.sign(stands), 0).astype(np.int64)
        stands = np.where(over, stands, worth(AHEAD) * judge(duels.see())).reshape(groups, TRIES)
        better = stands - stands.mean(1, keepdims=True)
        order = (-better + rng.random(better.shape) * 1e-9).argsort(1)
        rank = order.argsort(1)
        lesson = busy[:, None] & (better >= CLEAR) & ((rank == 0) | ((rank < BEST) & (stands > 0)))
        rows = np.arange(GO)[:, None] < length * lesson.ravel()
        kept.append([np.stack(v)[rows] for v in (seen, moves, tanks)])
        chosen = first + np.where(free, rng.integers(TRIES, size=groups), order[:, 0])
        played += GO
        out = busy & ((done[chosen] != 0) | (played >= seconds * 15))
        ended[now_at[out]] = done[chosen][out]
        busy &= ~out
        on = np.flatnonzero(busy)
        if len(on):
            duels.load(places[on].ravel(), there, np.repeat(chosen[on], TRIES))
    return *(np.concatenate(v) for v in zip(*kept)), ended


def room_for(room, count):
    """The memory that a process shares: what both cars see, the same for Nexto, in which matches they know nothing of before, their moves,
    which full tank the bot was told of, and what the judge says."""
    out, at = [], 0
    for shape, kind in ((2, count, 98), np.float32), ((count, 96), np.float32), ((count,), np.int64), ((2, count), np.int64), ((count,), np.int64), ((count,), np.float32):
        out.append(np.ndarray(shape, kind, room.buf, at))
        at += out[-1].nbytes + 63 & -64
    return out


def size_of(count):
    return 64 * 8 + count * (2 * 98 * 4 + 96 * 4 + 8 + 2 * 8 + 8 + 4)


def work(pipe, name, count, tables, rows, seconds, share, seed):
    """A process. It plays its matches, sends what the judge can learn from, waits for the judge, and practises its share of the moments."""
    room, rng = SharedMemory(name), np.random.default_rng(seed)
    inputs, bare, fresh, moves, tanks, says = room_for(room, count)

    def ask(x, new, tries):
        inputs[:], bare[:], fresh[:] = x, duels.bare(), new
        pipe.send(("moves", tries))
        pipe.recv()
        return moves.copy(), tanks.copy()

    def judge(x):
        inputs[:] = x
        pipe.send(("judge",))
        pipe.recv()
        return says.astype(np.float64)

    try:
        duels = Duels(count, tables)
        moments, rest, *about = matches(duels, ask, rows, rng)
        pipe.send(("played", *about))
        pipe.recv()
        some = [(kind, one) for kind, all_ in moments.items() for one in rng.permutation(len(all_))[:round(MOMENTS[kind] * share)]]
        some = [some[k] for k in rng.permutation(len(some))]
        *rows, ended = drill(duels, ask, judge, [moments[kind][k] for kind, k in some], rng, seconds)
        pipe.send(("practised", rows, rest, [(kind, how) for (kind, _), how in zip(some, ended.tolist())]))
        pipe.recv()  # nothing more comes. On Windows what it sent could be lost if it ended first
    except (EOFError, OSError):  # the program was stopped
        return
    except Exception:
        pipe.send(("failed", traceback.format_exc()))


class RealNexto:
    """Nexto itself as the other car, as nexto_bc.Teacher plays it: always the move that it finds best."""

    def __init__(self, package, device):
        from nexto_batch import BatchTeacher
        from nexto_bc import Teacher
        self.net = BatchTeacher(Teacher(Path(package)), device)
        self.table = self.net.table

    def sees(self, bare):
        """What Duels.bare() says, in the form of nexto_batch.py. The blue cars' last moves are left out, they only count for the blue cars."""
        cars, last, pressed = bare[:, :52].reshape(-1, 26), bare[:, 95].astype(int), np.zeros((len(bare), 2, 8), np.float32)
        cars = np.concatenate([cars[:, :6], cars[:, 9:12], cars[:, 15:18], cars[:, 6:9], cars[:, BOOST:BOOST + 1] / 100, cars[:, DEMO:DEMO + 1],
                               cars[:, DOWN:DOWN + 2]], 1).reshape(-1, 2, 19)
        pressed[:, 1] = self.table[last] * (last >= 0)[:, None]
        return cars, bare[:, 52:61], bare[:, 61:95] == 0, pressed

    def best(self, bare):
        """Its moves [n] in the orange cars."""
        import torch

        with torch.autocast("cuda", enabled=False):
            return self.net.logits(*self.sees(bare))[:, 1].argmax(-1).cpu().numpy()


class Table:
    """Both bots and the judge, on the graphics card, for all processes."""

    def __init__(self, bots, device, seed):
        import torch
        from bc_loader import IS_BIG

        self.bots, self.device, self.judge = bots, device, None
        self.big = torch.tensor([-1, *np.flatnonzero(IS_BIG)], device=device)
        self.rng, self.luck = torch.Generator(device).manual_seed(seed), {}

    def chance(self, *shape):
        import torch
        return -torch.empty(shape, device=self.device).exponential_(generator=self.rng).clamp_min(1e-20).log()

    def tank(self, bot, x, key, fresh, tries):
        """The full tank that each car is on the way to, as tanks.Tanks draws it, the same in all tries of a moment."""
        import torch
        import errand
        from tanks import HIT, SHARPEN

        some = x[::tries]
        luck = self.chance(len(some), 7)
        old = self.luck.get(key)
        if old is not None and len(old) == len(some):
            new = fresh[::tries] | (torch.rand(len(some), device=self.device, generator=self.rng) < 1 / errand.AHEAD) | (some[:, errand.BOOST] > .97)
            luck = torch.where(new[:, None], luck, old)
        self.luck[key] = luck
        choice = (SHARPEN * bot.tanks(x).float().log_softmax(1) + luck.repeat_interleave(tries, 0)).argmax(1)
        return self.big[torch.where(x[:, HIT] > .5, choice, 0)]

    def moves(self, asked):
        """asked: [(who asks, the names of its two bots, inputs [2, n, 98], bare [n, 96], fresh [n], tries)]. Gives each of them its moves [2, n] and tanks [n]."""
        import torch
        from every_play import tell, unfold
        from loader import OBJ_LENGTHS

        out = [[None, None, None] for _ in asked]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            for name in dict.fromkeys(name for _, names, *_ in asked for name in names):
                bot, parts, seats = self.bots[name], [], []
                if name == REAL:
                    some = [k for k, (_, names, *_) in enumerate(asked) if names[1] == REAL]
                    best = bot.best(np.concatenate([asked[k][3] for k in some]))
                    for k, one in zip(some, np.split(best, np.cumsum([len(asked[k][3]) for k in some]))):
                        out[k][1] = one
                    continue
                for k, (who, names, inputs, _, fresh, tries) in enumerate(asked):
                    for side in (s for s in (0, 1) if names[s] == name):
                        x = unfold(torch.from_numpy(inputs[side]).to(self.device))
                        if bot.told:
                            tank = self.tank(bot, x, (who, side), torch.from_numpy(fresh != 0).to(self.device), tries)
                            x = tell(x, tank, torch.full_like(tank, -1), bot.good, bot.yaw, bot.air)
                            if side == 0:
                                out[k][2] = tank.cpu().numpy()
                        parts.append(x)
                        seats.append((k, side, tries))
                odds = torch.cat([bot.model(*some.split(OBJ_LENGTHS, 1)).float() for some in torch.cat(parts).split(16384)]) / HEAT
                for (k, side, tries), one in zip(seats, odds.split([len(x) for x in parts])):
                    luck = self.chance(*one.shape) if side == 0 else self.chance(len(one) // tries, one.shape[1]).repeat_interleave(tries, 0)
                    out[k][side] = (one + luck).argmax(1).cpu().numpy()
        return [(np.stack(both), np.full(len(both[0]), -1) if tank is None else tank) for *both, tank in out]

    def says(self, inputs):
        """The blue car's chance less the orange one's [n], from what both see [2, n, 98]."""
        import torch
        with torch.inference_mode():
            odds = self.judge(torch.from_numpy(inputs.reshape(-1, 98)).to(self.device)).sigmoid()
        lead = (odds[:, 0] - odds[:, 1]).reshape(2, -1)
        return ((lead[0] - lead[1]) / 2).cpu().numpy()


def new_judge():
    """A small network: two odds from a row [n, 98], that this car and that the other one scores soon."""
    import torch
    import torch.nn as nn
    from every_play import unfold
    from model.sight import Sight

    class Judge(nn.Module):
        def __init__(self, width=512):
            super().__init__()
            self.eyes = Sight(fine=True)
            size = len(self.eyes.mu)
            self.net = nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
            nn.init.constant_(self.net[-1].bias, -2.5)

        def forward(self, x):
            return self.net(self.eyes(unfold(x.float())))

    return Judge()


def learn_judge(x, came, check, device, steps=STEPS, seed=67):
    """The judge, from rows [n, 98] and what the next goal was worth [n, 2]. The rows `check` [n] only show how good it is."""
    import torch
    import torch.nn.functional as F
    from bc_loader import PAD_XY, load_action_table
    from every_play import KEPT, unfold
    from loader import OBJ_LENGTHS
    from model.mirror import Mirror

    torch.manual_seed(seed)
    unseen, unseen_came = torch.from_numpy(x[check]), came[check]
    x, came = torch.from_numpy(x[~check]), torch.from_numpy(came[~check])
    n = len(x)
    judge, mirror = new_judge().to(device), Mirror(load_action_table(), PAD_XY, device)
    judge.eyes.scale_to(unfold(x[torch.randperm(n)[:50_000]].to(device).float()))
    optim = torch.optim.AdamW(judge.parameters(), lr=RATE, weight_decay=.05)
    size = min(BATCH, n)
    for step in range(steps):
        rows = torch.randint(n, (size,))
        now, y = x[rows].to(device).float(), came[rows].to(device)
        turned = torch.cat(mirror.image(unfold(now).split(OBJ_LENGTHS, 1)), 1)[:, KEPT]
        now = torch.where(torch.rand(size, 1, device=device) < .5, turned, now)
        for group in optim.param_groups:
            group["lr"] = RATE * min(1, (step + 1) / 100) * (.02 + .49 * (1 + np.cos(np.pi * step / steps)))
        loss = F.binary_cross_entropy_with_logits(judge(now), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.)
        optim.step()
    judge.eval()
    with torch.inference_mode():
        odds = torch.cat([judge(some.to(device)).sigmoid().cpu() for some in unseen.split(8192)])
    said, was = (odds[:, 0] - odds[:, 1]).numpy(), unseen_came[:, 0] - unseen_came[:, 1]
    return judge, float(np.corrcoef(said, was)[0, 1])


class Helper:
    """One of the processes."""

    def __init__(self, names, count, tables, *about):
        context = multiprocessing.get_context("spawn")
        self.names = names
        self.room = SharedMemory(create=True, size=size_of(count))
        self.inputs, self.bare, self.fresh, self.moves, self.tanks, self.says = room_for(self.room, count)
        self.pipe, there = context.Pipe()
        self.process = context.Process(target=work, args=(there, self.room.name, count, tables, *about), daemon=True)
        main = sys.modules["__main__"].__dict__
        file = main.pop("__file__", None)  # or each process would load all that the running program does, PyTorch too
        try:
            self.process.start()
        finally:
            if file is not None:
                main["__file__"] = file
        there.close()

    def close(self):
        self.process.terminate()
        self.process.join()
        self.pipe.close()
        self.inputs = self.bare = self.fresh = self.moves = self.tanks = self.says = None
        self.room.close()
        self.room.unlink()


def serve(team, table, until):
    """Answers what the processes ask, until each of them has sent `until`. Returns {process: what it sent}."""
    out = {}
    while len(out) < len(team):
        asked = []
        open_ = [helper for helper in team if helper not in out]
        ready = wait([helper.pipe for helper in open_] + [helper.process.sentinel for helper in open_])
        for helper in open_:
            if helper.pipe not in ready and helper.process.sentinel not in ready:
                continue
            try:
                if helper.pipe not in ready and not helper.pipe.poll():  # on Windows the pipe of a process that died early stays open
                    raise EOFError
                kind, *about = helper.pipe.recv()
            except (EOFError, ConnectionResetError):
                team.remove(helper)
                helper.close()
                print("  One process was ended from outside, most likely for want of memory. The others go on without its part.", flush=True)
                if not team:
                    raise RuntimeError("all processes were ended from outside, most likely for want of memory") from None
                continue
            if kind == "failed":
                raise RuntimeError(f"a process failed\n{about[0]}")
            if kind == until:
                out[helper] = about
            elif kind == "judge":
                helper.says[:] = table.says(helper.inputs)
                helper.pipe.send(None)
            else:
                asked.append((helper, *about))
        if asked:
            answers = table.moves([(id(helper), helper.names, helper.inputs, helper.bare, helper.fresh, tries) for helper, tries in asked])
            for (helper, _), (moves, tanks) in zip(asked, answers):
                helper.moves[:], helper.tanks[:] = moves, tanks
                helper.pipe.send(None)
    return out


def practise(bots, name, others, device="cuda", workers=6, seed=67, count=MATCHES, rows=ROWS, seconds=SECONDS, steps=STEPS):
    """The bot `name` practises against the others, each process against one of them. bots: {name: bot} as clean_shards.open_bot opens them.
    Returns the lessons, and rows of the rest of its play in the matches: what it saw [n, 98], its moves [n] and which full tank it was
    told of [n], of both."""
    start, table, team = time.monotonic(), Table(bots, device, seed), []

    def minutes():
        return f"{(time.monotonic() - start) / 60:.1f} minutes"

    try:
        for k in range(workers):
            names = name, others[k % len(others)]
            team.append(Helper(names, count, [bots[n].table for n in names], rows, seconds, 1 / workers, [seed, k]))
        played = serve(team, table, "played")
        learned = [np.concatenate([about[k] for about in played.values()]) for k in range(3)]
        print(f"  {count * len(team) * rows / 900:,.0f} minutes of matches ({minutes()})", flush=True)
        table.judge, right = learn_judge(*learned, device, steps, seed)
        print(f"  the judge has learned from {len(learned[0]):,} rows. What it says and what came agree by {right:.2f} in matches it hasn't seen (1 = always, 0 = by chance; .65 to .7 in the lab) ({minutes()})", flush=True)
        for helper in team:
            helper.pipe.send(None)
        kept = serve(team, table, "practised")
    finally:
        for helper in team:
            helper.close()
    for other in dict.fromkeys(others):
        for kind in MOMENTS:
            ends = np.array([how for helper, about in kept.items() if helper.names[1] == other for one, how in about[2] if one == kind])
            print(f"  practice against {other}, from {kind}: {len(ends):,} plays, {(ends > 0).sum():,} ended in a goal, {(ends < 0).sum():,} in one against it", flush=True)
    lessons, rest = ([np.concatenate([about[which][k] for about in kept.values()]) for k in range(3)] for which in range(2))
    print(f"  {len(lessons[1]):,} rows to learn from, and {len(rest[1]):,} of the rest of its play ({minutes()})", flush=True)
    return lessons, rest


def told(bot, seen, tanks):
    """What the bot saw [n, 98], with the tank that it was told of."""
    import torch
    from every_play import KEPT, tell, unfold

    if not bot.told:
        return seen
    out = []
    for some in np.array_split(np.arange(len(seen)), len(seen) // 65536 + 1):
        tank = torch.from_numpy(tanks[some])
        out.append(tell(unfold(torch.from_numpy(seen[some].astype(np.float32))), tank, torch.full_like(tank, -1), bot.good, bot.yaw, bot.air)[:, KEPT].numpy())
    return np.concatenate(out)


def lessons(bots, name, others, device="cuda", **how):
    """What practise() gives, as practice.py keeps the rows of a round: {"seen_judged": [n, 98], "move_judged": [n], "seen_matches": ..., "move_matches": ...}."""
    out = {}
    for kind, (seen, moves, tanks) in zip(("judged", "matches"), practise(bots, name, others, device, **how)):
        out |= {f"seen_{kind}": told(bots[name], seen, tanks).astype(np.float16), f"move_{kind}": moves.astype(np.int16)}
    return out
