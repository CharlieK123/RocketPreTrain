"""What loader.py and bc_loader.py work out for the rows of a shard, many games at once instead of row by row.

bc_loader.Reconstructor asks the simulator once per row and car whether the wheels touch something, and keeps track of
jumps and flips in Python. Most rows don't need the simulator: far from walls and ball a car either clearly stands on
the floor or clearly doesn't. The rest are "when did this last happen" questions, which numpy answers for all rows
together. The results are the same bits, and test_prepare_shards.py holds the two against each other.
"""
import numpy as np
import RocketSim as rs

import bc_loader as L
import timing_repair as T
from flips import exact
from on_time import on_time
from smooth_rows import smooth_rows
from model.observation import ANG_SCALE, GOALS, POS_DIV, POS_SCALE, VEL_SCALE

K = L.K
REACH = 75  # units from a car's middle that a wheel can feel at most (66)
FLAT = 3700, 4700, 7500  # |x|, |y| and |x| + |y| up to where the floor is flat, a car's length included
UNSURE = .2  # units. Closer to the edge of touching the floor than this, the simulator decides
BULLET = 50  # units to one of the physics engine's


def last(mask, start):
    """The number of the last row up to each one where mask holds, in the same game or stretch, else -1. start: its first row."""
    at = np.maximum.accumulate(np.where(mask, np.arange(len(mask)), -1))
    return np.where(at >= start, at, -1)


class Wheels:
    """Whether at least three wheels of a car touch something, as bc_loader.ContactProbe says."""

    def __init__(self, body):
        config = getattr(rs.CarConfig, body)
        self.arena = rs.Arena()
        self.car = self.arena.add_car(rs.Team.BLUE, config)
        about = self.car.get_config()
        self.feet = []  # where a wheel's ray starts, and how long it is
        for wheels in (about.front_wheels, about.back_wheels):
            x, y, z = wheels.connection_point_offset
            long = wheels.suspension_rest_length + wheels.wheel_radius - K.BTVehicle.SUSPENSION_SUBTRACTION * BULLET
            self.feet += [((x, y, z), long), ((x, -y, z), long)]

    def __call__(self, car, ball):
        """car [n, 26], ball [n, 9] in shard units, true orientation."""
        x, y, z = car[:, 0], car[:, 1], car[:, 2]
        near = ((car[:, :3] - ball[:, :3]) ** 2).sum(1) < (REACH + 100) ** 2
        # The simulator looks for the ball where the row before had it, so that one is asked as well.
        near[:-1] |= near[1:]
        open_floor = (np.abs(x) < FLAT[0]) & (np.abs(y) < FLAT[1]) & (np.abs(x) + np.abs(y) < FLAT[2]) & (z < 1900) & ~near
        # How far under the floor each wheel's ray ends.
        deep = np.stack([(long - pz) * car[:, 17] - px * car[:, 11] - py * car[:, 14] - z for (px, py, pz), long in self.feet], 1)
        above = np.stack([z + px * car[:, 11] + py * car[:, 14] + pz * car[:, 17] for (px, py, pz), _ in self.feet], 1)
        touch = ((deep > 0) & (above > 0)).sum(1) >= 3
        ask = ~open_floor | ((np.minimum(np.abs(deep), np.abs(above)).min(1) < UNSURE) & (z < REACH))
        touch &= z < REACH
        for i in np.flatnonzero(ask).tolist():
            touch[i] = self.ask(car[i].tolist(), ball[i].tolist())
        self.asked = ask.sum()
        return touch

    def ask(self, c, b):
        s = rs.CarState()
        s.is_on_ground = False
        s.pos, s.rot_mat = rs.Vec(*c[:3]), rs.RotMat(*c[9:18])
        s.vel, s.ang_vel = rs.Vec(*(v * .1 for v in c[3:6])), rs.Vec(*(v * .001 for v in c[6:9]))
        self.car.set_state(s)
        s = rs.BallState()
        s.pos, s.vel = rs.Vec(*b[:3]), rs.Vec(*(v * .1 for v in b[3:6]))
        self.arena.ball.set_state(s)
        self.arena.step(1)
        return self.car.get_state().is_on_ground


def mechanics(c, touch, times, reset, start):
    """[n, 4]: wheels down, a flip left, jumping, flipping, as bc_loader.car_features. touch: from Wheels. start: first row of each row's game."""
    n = len(c)
    good, rows = L.usable(c), np.arange(n)
    fresh = good & (reset | ~np.r_[False, good[:-1]])
    begin = np.maximum.accumulate(np.where(fresh, rows, 0))
    counters = np.rint(c[:, 19:22]).astype(np.int32)
    active, delta = counters & 1, np.diff(counters, axis=0, prepend=counters[:1])
    onset = (delta > 0) & ((active == 1) | (delta >= 2)) & (good & ~fresh)[:, None]
    jump, dodge, double = onset.T

    def since(mask):
        """Seconds since mask last held, inf if it hasn't in this stretch."""
        at = last(mask, begin)
        return np.where(at >= 0, times - times[at], np.inf), at

    jumped, _ = since(jump)
    dodged, _ = since(dodge)
    doubled, _ = since(double)
    jumping = good & (active[:, 0] == 1) & (jumped < K.JUMP_MAX_TIME)
    pressed = jump | dodge | double
    ground = good & touch & ~pressed & ~jumping & ~(np.minimum(np.minimum(jumped, dodged), doubled) < .10)
    used = dodge | double
    _, spent_at = since(used)
    _, free_at = since(good & ((jump & ~used) | ground))
    spent = spent_at > free_at
    landed = np.r_[False, ground[:-1]] & ~fresh
    _, left_at = since(good & ~ground & landed & ~pressed & ~jumping & ~spent)
    _, over_at = since(good & (jump | used | ground))
    untimed = left_at > over_at
    _, ground_at = since(ground)
    _, begun_at = since(good & (jump | jumping))
    timed = (begun_at > ground_at) & (times[begun_at] + K.DOUBLEJUMP_MAX_DELAY - times > 0)
    flipping = good & (active[:, 1] == 1) & (dodged < K.FLIP_TORQUE_TIME)
    return np.stack([ground, good & ~ground & ~spent & (untimed | timed), jumping, flipping], 1)


def pads(cars, times, reset, start):
    """[n, 34]: how long until each pad is back, as bc_loader.pad_features."""
    n = len(times)
    who, when, which = [], [], []
    for k, c in enumerate(cars):
        valid = L.usable(c)
        gain = np.diff(c[:, 18], prepend=c[:1, 18]) * (100 / 255)
        first = np.r_[True, start[1:] != start[:-1]]
        gain[first] = 0
        i = np.flatnonzero((gain > 1) & valid & ~reset)
        best, chosen, going = np.full(len(i), np.inf), np.full(len(i), -1), np.ones(len(i), bool)
        for back in range(5):
            j = i - back
            going &= j > start[i]
            j = np.maximum(j, 1)
            going &= ~((times[i] - times[j] > .20) | reset[j] | ~valid[j - 1])
            a, b = c[j - 1, :3], c[j, :3]
            v = b - a
            going &= ~(np.linalg.norm(v, axis=1) > np.maximum(450, 2600 * (times[j] - times[j - 1]) + 100))
            to = L.PAD_XY[None] - a[:, None, :2]
            length = v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1]
            u = np.clip((to[..., 0] * v[:, None, 0] + to[..., 1] * v[:, None, 1]) / np.maximum(1, length)[:, None], 0, 1)
            dist = np.linalg.norm(to - u[..., None] * v[:, None, :2], axis=2)
            score = dist / (L.RADIUS + 30) + ((times[i] - times[j]) * 2)[:, None]
            score[(a[:, None, 2] + u * v[:, None, 2] > 170) | (dist > L.RADIUS + 30) | ((gain[i] > 14)[:, None] & ~L.IS_BIG)] = np.inf
            pad = score.argmin(1)
            score = score[np.arange(len(i)), pad]
            better = going & (score < best)
            best[better], chosen[better] = score[better], pad[better]
        found = chosen >= 0
        when.append(i[found])
        which.append(chosen[found])
    when, which = np.concatenate(when), np.concatenate(which)
    out = np.zeros((n, 34), np.float32)
    ends = np.append(np.flatnonzero(reset), n)
    order = np.lexsort((when, which))
    pad_before, end, ready = -1, -1, -np.inf
    stop_of = ends[np.searchsorted(ends, when, side="right")]
    for i, p, stop in zip(when[order].tolist(), which[order].tolist(), stop_of[order].tolist()):
        if p != pad_before or i >= end:  # another pad, or another stretch
            pad_before, end, ready = p, stop, -np.inf
        t = times[i]
        if t < ready - 1e-5:
            continue
        ready = t + L.COOLDOWN[p]
        until = min(stop, i + int(np.searchsorted(times[i:stop], ready)))
        out[i:until, p] = (ready - times[i:until]) / L.COOLDOWN[p]
    return out


# ---------------------------------------------------------------- whose inputs were recorded early

AGES = T.AGES.astype(np.float32)
STEP = float(T.AGES[1])
HISTORY = 32  # new bodies before a take-off. After 30 the age filter has forgotten where it began
WIDE = 6  # standard deviations of the filter's bell curve that count


def frame_ticks(dt):
    """timing_repair.frame_ticks, for each different spacing once."""
    spacing, count = np.unique(dt[(dt > .02) & (dt < .2)] * 120, return_counts=True)
    if not len(spacing):
        return 4.0
    step = np.arange(3.6, 6.3, .02)
    frames = spacing[:, None] / step
    error = np.abs(frames - np.round(frames)) * step
    order = error.argsort(0, kind="stable")
    error, below, n = np.take_along_axis(error, order, 0), count[order].cumsum(0), count.sum()
    middle = [np.take_along_axis(error, (below <= k).sum(0)[None], 0)[0] for k in ((n - 1) // 2, n // 2)]
    return float(step[((middle[0] + middle[1]) / 2 + .03 * (6.3 - step)).argmin()])


def follow(prior, limit, moved, wide, trusted, begun):
    """timing_repair.body_ages for many cars at once: the age of each one's last body, and how well the times suit the motion.

    One row per car, one column per new body: how old it can be at most, by how many ticks more time passed than the car
    needed for its way, how far off that can be, and whether it can be trusted. begun is False before a car's first column,
    and there p stays at the prior, which is even up to so many ticks.
    """
    n, cells = len(prior), len(AGES)
    p = (AGES < prior[:, None]).astype(np.float32) + np.float32(1e-6)
    p /= p.sum(1, keepdims=True)
    score, one = np.zeros(n), np.arange(n)[:, None]
    for t in range(limit.shape[1]):
        go = begun[:, t]
        if not go.any():
            continue
        q = (AGES < limit[:, t, None]).astype(np.float32) + np.float32(1e-6)
        use = np.flatnonzero(trusted[:, t] & go)
        if len(use):
            s, d = wide[use, t], moved[use, t] / STEP
            half = int(np.ceil(WIDE * s.max() / STEP))
            shift = np.clip(np.rint(d), -cells - half, cells + half).astype(np.int64)
            # like[i] = the sum over j of p[j] exp(-((i - j - d) STEP / s)^2 / 2)
            room = cells + 2 * half + 2
            wall = np.zeros((len(use), cells + 2 * room), np.float32)
            wall[:, room:room + cells] = p[use]
            near = wall[one[:len(use)], room + np.arange(-half, cells + half) - shift[:, None]]
            z = (np.arange(-half, half + 1) + (shift - d)[:, None]) * STEP / s[:, None]
            bell = np.exp(-.5 * z * z).astype(np.float32)
            like = np.full((len(use), cells), 2e-3, np.float32)
            for k in range(2 * half + 1):
                like += bell[:, k, None] * near[:, 2 * half - k:2 * half - k + cells]
            q[use] *= like / q[use].sum(1, keepdims=True)
            score[use] += np.log(q[use].sum(1) / s)
        q /= q.sum(1, keepdims=True)
        p = np.where(go[:, None], q, p)
    return p @ AGES, score / np.maximum((trusted & begun).sum(1), 1)


def bodies(x, dt, oldest=16):
    """What follow needs to know about each new body of a car or the ball, and in which rows they came."""
    now = np.cumsum(dt) * 120
    new = np.flatnonzero(np.r_[False, (x[1:, :18] != x[:-1, :18]).any(1)])
    ticks, trusted = T.travel_ticks(x)
    seen = now[np.r_[0, new[:-1]]] if len(new) else now[:0]
    limit = np.minimum(now[new] - now[new - 1], oldest) + .25
    return new, limit, now[new] - seen - ticks[new], ticks[new], trusted[new]


def columns(parts, width):
    """Sequences of different lengths as one table, each ending in the last column."""
    out = np.zeros((len(parts), width), np.result_type(parts[0]) if parts else np.float64)
    for row, part in zip(out, parts):
        row[width - len(part):] = part
    return out


def row_clocks(games):
    """timing_repair.row_clock for each game's rows [n, 70]."""
    out, open_, parts = [], [], []
    for g, a in enumerate(games):
        dt, factor = a[:, 69].astype(np.float64), T.clock_factor(a)
        out.append(dt)
        if abs(factor - 1) < .012:
            continue
        moving = np.convolve(np.linalg.norm(a[:, 3:6], axis=1) > 3000, np.ones(1200), "valid")
        s = slice(int(moving.argmax()), int(moving.argmax()) + 1200)
        ball, frame = a[s, :9].astype(np.float64), frame_ticks(dt)
        for f in (1, factor):
            parts.append((2 * frame * f, bodies(ball, dt[s] * f, frame * f)))
        open_.append((g, factor))
    if open_:
        fit = score_of(parts).reshape(-1, 2)
        for (g, factor), (stored, other) in zip(open_, fit):
            if other > stored + .02:
                out[g] = out[g] * factor
    return out


def score_of(parts, size=256):
    out = []
    for k in range(0, len(parts), size):
        prior, some = zip(*parts[k:k + size])
        width = max(len(b[0]) for b in some)
        limit, moved, ticks = (columns([b[i] for b in some], width) for i in (1, 2, 3))
        trusted = columns([b[4] for b in some], width)
        begun = columns([np.ones(len(b[0]), bool) for b in some], width)
        out.append(follow(np.array(prior), limit, moved, .45 + .03 * ticks, trusted, begun)[1])
    return np.concatenate(out)


def early_by(games, size=1024):
    """[games, 2]: by how many rows each player's inputs were recorded before their car, as more_shards.early_rows says."""
    parts, found = [], []
    for g, (a, dt) in enumerate(zip(games, row_clocks(games))):
        frame, now = None, np.cumsum(dt) * 120
        for k, o in enumerate(T.CARS):
            car = a[:, o:o + 26]
            count = np.round(car[:, 19].astype(np.float64))
            i = np.flatnonzero((np.diff(count) > 0) & (count[1:] % 2 == 1)) + 1
            i = i[(i >= 3) & (i <= len(car) - 5)]
            i = i[~((car[i - 2, 2] > 18.5) | (car[i - 1, 2] > 18.5)) & (car[i - 1, 17] >= .99)]
            if len(i) < 3:
                continue
            new = np.r_[True, (car[1:, :18] != car[:-1, :18]).any(1)]
            rises = new[i[:, None] + np.arange(4)] & (car[i[:, None] + np.arange(4), 5] > 2000)
            i, up = i[rises.any(1)], (i + rises.argmax(1))[rises.any(1)]
            high = car[up, 2].astype(np.float64) - 17
            ok = (0 < high) & (high < 90)
            i, up, high = i[ok], up[ok], high[ok]
            if len(i) < 3:
                continue
            frame = frame or frame_ticks(dt)
            rows, *about = bodies(car, dt)
            air = (np.sqrt(292 ** 2 + 1616 * high) - 292) / 808 * 120
            at = np.searchsorted(rows, up)  # up is a row with a new body
            for e, first in zip(at + 1, np.maximum(at + 1 - HISTORY, 0)):
                parts.append((2 * frame, *(x[first:e] for x in about)))
            found.append((g, k, now[up] - air - now[i]))
    ages = []
    for j in range(0, len(parts), size):
        prior, *some = zip(*parts[j:j + size])
        begun = columns([np.ones(len(x), bool) for x in some[0]], HISTORY)
        limit, moved, ticks, trusted = (columns(x, HISTORY) for x in some)
        ages.append(follow(np.array(prior), limit, moved, .45 + .03 * ticks, trusted, begun)[0])
    ages, out, j = np.concatenate(ages) if ages else [], np.zeros((len(games), 2), int), 0
    for g, k, since in found:
        lead = np.median(since - np.minimum(ages[j:j + len(since)], 24)) + 5
        out[g, k] = round(float(lead) / 8) if lead > 3.5 else 0
        j += len(since)
    return out


# ---------------------------------------------------------------- the inputs


def inputs(a, mechanics, pads, view):
    """[n, 98] FP16: the inputs of rows a [n, 70] that every_play.keep keeps, as player `view` sees them.

    model.observation.ObservationBuilder.from_bc, one column at a time. mechanics: [n, 4] of both cars.
    """
    out = np.empty((len(a), 98), np.float16)
    turn = np.float32(-1 if view else 1)  # the other player sees the field turned by half a circle
    for s in range(0, len(a), 8192):
        s = slice(s, s + 8192)
        x, y = np.ascontiguousarray(a[s].T), np.empty((98, len(a[s])), np.float32)
        me, opp = x[10:36], x[36:62]
        if view:
            me, opp = opp, me
        demo = opp[24] > .5
        axes = me[9:12], me[12:15], me[15:18]

        def seen(v, scale):
            """A vector along the car's own axes."""
            return [(f[0] * v[0] + f[1] * v[1] + f[2] * v[2]) / scale for f in axes]

        def field(v):
            return v[0] * turn, v[1] * turn, v[2]

        def speed(car):
            return car[3:6] / np.float32(10)

        def spin(car):
            return car[6:9] / np.float32(1000)

        place, going = me[:3], speed(me)
        y[:3] = field(place) / POS_DIV[:, None]
        y[3:6], y[6:9] = seen(going, VEL_SCALE), seen(spin(me), ANG_SCALE)
        y[9:12], y[12:15] = field(me[9:12]), field(me[15:18])
        y[15], y[16:20] = me[18] / np.float32(255), mechanics[view][s].T
        for k, goal in enumerate(GOALS):
            y[20 + 3 * k:23 + 3 * k] = seen([goal[0] - place[0], goal[1] * turn - place[1], goal[2] - place[2]], POS_SCALE)
        y[26:29], y[29:32] = seen(opp[:3] - place, POS_SCALE), seen(speed(opp) - going, VEL_SCALE)
        y[32:35], y[35:38], y[38:41] = seen(spin(opp), ANG_SCALE), seen(opp[9:12], 1), seen(opp[15:18], 1)
        y[41], y[42:46] = opp[18] / np.float32(255), mechanics[1 - view][s].T
        y[26:46, demo] = 0
        y[46], y[47] = opp[24], np.clip(opp[25] / np.float32(3), 0, 1)
        y[48:51], y[51:54] = seen(x[:3] - place, POS_SCALE), seen(speed(x) - going, VEL_SCALE)
        y[54:57] = seen(spin(x), ANG_SCALE)
        y[57], y[58:60], y[63] = x[62] / np.float32(300), x[63:65], x[68]
        y[60], y[61], y[62] = x[[66, 65] if view else [65, 66]][0], x[[65, 66] if view else [66, 65]][0], x[67] * turn
        y[60:63] /= np.float32(10)
        y[64:] = np.clip(pads[s, ::-1] if view else pads[s], 0, 1).T
        out[s] = y.T
    if not np.isfinite(out).all():
        raise ValueError("Some inputs are not finite")
    return out


# ---------------------------------------------------------------- what the player was up to, and how good it was
# As in errand.py, touch.py, pick_plays.py and every_play.py, for rows in the order in which they were played. Those
# modules load PyTorch, which costs every process that prepares rows a lot of memory on Windows.

TANK, TOUCH = 45, 30  # decisions ahead: 3 and 2 seconds
FAR, FIELD = 5120, np.float32([4096, 6000])  # what the inputs were divided by
GAMMA, LAMBDA, BINS = .995, .93, 40


def stretches(row):
    """For rows of one player in order: where a new stretch begins, and how many rows of it came before each row."""
    new = np.r_[True, row[1:] != row[:-1] + 1]
    n = np.arange(len(row))
    return new, n - np.maximum.accumulate(np.where(new, n, 0))


def next_tank(x, row):
    """errand.labels: which full tank the player picks up within 3 seconds, -1 = none. x: from inputs."""
    big = np.flatnonzero(L.IS_BIG)
    place, at, boost = L.PAD_XY[big], x[:, :2].astype(np.float32) * FIELD, x[:, 15].astype(np.float32)
    new, age = stretches(row)
    k = np.flatnonzero(~new & (np.r_[0, boost[1:] - boost[:-1]] > .13) & (boost > .985))
    gap = np.minimum(*(np.linalg.norm(at[q][:, None] - place[None], axis=2) for q in (k, k - 1)))
    near = gap.min(1) < 450
    k, pad, out = k[near], big[gap.argmin(1)[near]], np.full(len(x), -1, np.int8)
    for h in range(TANK, 0, -1):  # the next tank wins over a later one
        ok = age[k] >= h
        out[k[ok] - h] = pad[ok]
    return out


def next_touch(x, row):
    """touch.labels of touch.facts: rows until the player's next touch, -1 if none within 2 seconds or the other is first."""
    x = x[:, :57].T.astype(np.float32)
    ahead, up = x[9:12], x[12:15]
    right = [up[1] * ahead[2] - up[2] * ahead[1], up[2] * ahead[0] - up[0] * ahead[2], up[0] * ahead[1] - up[1] * ahead[0]]
    going = (x[51:54] + x[3:6]) * np.float32(VEL_SCALE)
    speed = [ahead[j] * going[0] + right[j] * going[1] + up[j] * going[2] for j in range(3)]
    ball, other = x[48:51] * np.float32(FAR), x[26:29] * np.float32(FAR)
    own, theirs = (np.sqrt((v * v).sum(0)) for v in (ball, ball - other))
    new, age = stretches(row)
    change = np.stack([v[1:] - v[:-1] for v in speed]) + np.float32([[0], [0], [43]])
    hit = np.flatnonzero(~new[1:] & (np.sqrt((change * change).sum(0)) > 250))
    own, theirs = (np.minimum(d[hit], d[hit + 1]) for d in (own, theirs))
    left = []
    for k in hit[(own < 330) & (own <= theirs)], hit[(theirs < 330) & (theirs < own)]:
        left.append(np.full(len(row), TOUCH + 1, np.int8))
        for h in range(TOUCH, -1, -1):  # the next touch wins over a later one
            ok = age[k] >= h
            left[-1][k[ok] - h] = h
    return np.where((left[0] <= TOUCH) & (left[0] <= left[1]), left[0], np.int8(-1))


def gains(value, new):
    """pick_plays.gains: how much the value rises after each row, counting later rows less and less. new: a stretch begins."""
    first = np.flatnonzero(new)
    length = np.diff(np.append(first, len(value)))
    order = np.argsort(-length, kind="stable")  # the longest stretches first, all worked out from their ends at once
    end, length = (first + length)[order] - 1, length[order]
    v, out = value.astype(np.float64), np.zeros(len(value), np.float32)
    total, later, going = np.zeros(len(end)), v[end], len(end)
    for t in range(1, length[0] if len(length) else 0):
        going = np.searchsorted(-length, -t, side="left")  # those with more than t rows
        i = end[:going] - t
        now = v[i]
        total = (GAMMA * later[:going] - now) + GAMMA * LAMBDA * total[:going]
        out[i], later = total, now
    return out


def how_good(value, gain):
    """every_play.how_good: from -1 (worst) to 1 (best), the rank of a play's gain among those from as good a position."""
    bins = np.searchsorted(np.quantile(value[::17], np.linspace(0, 1, BINS + 1)[1:-1]), value).astype(np.uint8)
    order, out = np.argsort(bins, kind="stable"), np.empty(len(value), np.float32)
    for some in np.split(order, np.cumsum(np.bincount(bins, minlength=BINS))[:-1]):
        some = some[np.argsort(gain[some], kind="stable")]
        out[some] = (np.arange(len(some)) + .5) / max(len(some), 1) * 2 - 1
    return out


# ---------------------------------------------------------------- a whole shard

GAMES = 25  # that are worked on together. Their rows fit in the processor's cache
TOP, BEST = 12, .5  # as in every_play.py: moves of a label that stay, and from which rank on a play is kept
NEAR, HIGH, PUSH = 400, 25, .7  # flips that flips.exact plays again: units to the ball, the car's height, and how hard it is pushed


def flips_at_the_ball(car, ball, dt, start):
    """The last rows before a flip pushes the car, near the ball. car [n, 26] with its counters from on_time.py."""
    f = np.flatnonzero((np.diff(car[:, 20]) > 0) & (car[1:, 20] % 2 == 1))
    f = f[(f > start[f]) & (f + 3 < len(car))]
    f = f[start[f + 3] == start[f]]
    f = f[(np.linalg.norm(car[f, :3] - ball[f, :3], axis=1) < NEAR) & (car[f, 2] > HIGH) & (dt[f[:, None] + np.arange(1, 4)] < .11).all(1)]
    change = np.diff(car[f[:, None] + np.arange(-1, 4), 3:9], axis=1)  # of its speed and spin, over four steps
    push = np.hypot(change[..., 0], change[..., 1]) / 10 / 500 + np.hypot(change[..., 3], change[..., 4]) / 1000 / 3
    return f[push.max(1) > PUSH]


class Tools:
    """What is loaded once per process."""

    def __init__(self):
        self.bodies, self.wheels = L.Reconstructor().templates, {}
        self.table = L.load_action_table()
        self.presses = np.zeros(65536, bool)  # whether a label, 65535 for none, presses jump
        self.presses[:len(self.table)] = self.table[:, 5] > .5
        self.mapping = L.jump_mapping(self.table)
        self.exact = exact  # prepare_shards.py has other processes do it

    def touching(self, car, ball, kinds):
        """Wheels for the cars of several games. kinds: each row's car body."""
        touch, good = np.zeros(len(car), bool), L.usable(car)
        for kind in np.unique(kinds):
            name = self.bodies.get(int(kind), "OCTANE")
            if name not in self.wheels:
                self.wheels[name] = Wheels(name)
            some = np.flatnonzero(good & (kinds == kind))
            touch[some] = self.wheels[name](car[some], ball[some])
        return touch


def best_plays(raw, replays, labels, tools, room, value_of, as_before=False, every=False):
    """The best quarter of a shard's plays, by the names of every_play.py's files, and how many plays the shard has.

    raw [n, 70] and labels as stored, replays from the shard's metadata. room: [2n, 98] FP16, where the inputs of all
    plays are put. value_of(count): who is likely to score next, for that many rows of it. Jumps and flips are pressed
    where the car's body shows them (on_time.py), the places of cars and ball don't jump (smooth_rows.py), and flips at the
    ball also come as extra rows from their exact moment (flips.py). as_before: rows as more_shards.keep_plays makes them.
    every: all plays instead, in time order and without extra rows, by the names that foresee_ppo.Games reads. Their inputs are room[order].
    """
    usable_rows = labels["valid"] & L.countdown_mask(raw)
    ids = np.where(labels["valid"][:, None], labels["top1"], 65535).astype(np.uint16)
    eligible, force, back = (np.zeros((len(raw), 2), kind) for kind in (bool, np.int8, np.int8))
    known, count, flips = [], 0, []  # known: of each play its row, whose it is, and both plans
    for k in range(0, len(replays), GAMES):
        some = replays[k:k + GAMES]
        s = slice(some[0]["start"], some[-1]["start"] + some[-1]["length"])
        length = np.array([r["length"] for r in some])
        first = np.cumsum(length) - length
        games, start = [slice(b, b + n) for b, n in zip(first, length)], np.repeat(first, length)
        a = L.fix_orientation(raw[s].astype(np.float32))
        if not np.isfinite(a).all() or (a[:, 69] < 0).any():
            raise ValueError("A row isn't finite, or time runs backwards")
        clock = np.cumsum(a[:, 69], dtype=np.float64)
        times, reset = clock - clock[start], L.boundaries(a)
        reset[first] = True
        cars = a[:, 10:36], a[:, 36:62]
        live = [L.usable(c) for c in cars]
        fine = usable_rows[s] & np.concatenate([L.valid_rows(a[g]) for g in games])
        for v in range(2):
            eligible[s, v] = fine & live[v] & (live[1 - v] | (cars[1 - v][:, 24] > .5))
        if as_before:
            about = [{"start": b, "length": n} for b, n in zip(first, length)]
            force[s] = L.plan_corrections(raw[s], about, labels["valid"][s], trainable=eligible[s])
            for g, early in zip(games, early_by([a[g] for g in games])):
                for v in range(2):
                    back[s][g, v] = T.label_rows(ids[s][g, v], tools.table, early[v])
        else:
            for v, c in enumerate(cars):
                c[:, 19:22], back[s, v], force[s, v] = on_time(c, live[v], reset, start, tools.presses[ids[s, v]])
        bodies = [r.get("car_bodies") or (0, 0) for r in some]
        moves = [mechanics(c, tools.touching(c, a[:, :9], np.repeat([b[v] or 0 for b in bodies], length)), times, reset, start)
                 for v, c in enumerate(cars)]
        ready = pads(cars, times, reset, start)
        seen = a if as_before else smooth_rows(a, a[:, 69] * np.repeat([T.clock_factor(a[g]) for g in games], length), reset)
        for v in range(2):
            r = np.flatnonzero(eligible[s, v])
            x = room[count:count + len(r)]
            x[:] = inputs(seen[r], [m[r] for m in moves], ready[r], v)
            known.append((r + s.start, np.full(len(r), v, np.uint8), next_tank(x, r), next_touch(x, r)))
            count += len(r)
            if not as_before:
                f = flips_at_the_ball(cars[v], a[:, :9], a[:, 69], start)
                flips.append((f + s.start, np.full(len(f), v), a[f[:, None] + np.arange(4)], moves[1 - v][f], ready[f]))
    row, view, tank, touch = (np.concatenate(v) for v in zip(*known))
    value = value_of(count)
    gain = gains(value, stretches(row)[0])
    if every:
        game = np.searchsorted([r["start"] for r in replays], row, "right") - 1
        order = np.lexsort((row, view, game))
    else:  # the order in which bc_loader.build_bc_loader would have written them
        order = np.argsort(view, kind="stable")
        np.random.default_rng([67, 0]).shuffle(order)
    good = how_good(value[order], gain[order]).astype(np.float16)
    if not every:
        order, good = order[good > BEST], good[good > BEST]
    row, view = row[order], view[order]

    def label(row, view, force):
        """The moves of these rows' labels and their odds, with the jump button as force says."""
        source = row - back[row, view]
        source = np.where(eligible[source, view], source, row)
        _, moves, odds = L.remap_targets(labels["top1"][source, view].astype(np.int64), labels["topk_ids"][source, view].astype(np.int64),
                                         labels["topk_probs"][source, view].astype(np.float32), force[source if as_before else row, view], tools.mapping)
        return moves[:, :TOP].astype(np.int16), odds[:, :TOP].astype(np.float16)

    if every:
        some = [slice(a, a + 250_000) for a in range(0, len(row), 250_000)]  # all at once needs 2 GB more
        moves, odds = (np.concatenate(v) for v in zip(*(label(row[s], view[s], force) for s in some)))
        return {"order": order, "moves": moves, "odds": odds, "game": game[order].astype(np.int32), "player": view, "row": row.astype(np.int32), "good": good}, count
    kept = {"inputs": room[order], "plans": np.stack([tank, touch], 1)[order].astype(np.int8), "how_good": good, "row": row.astype(np.int32),
            "perspective": view}
    if not as_before:
        extra = at_the_moment(flips, row, view, force, label, tools)
        for name in "inputs", "row", "perspective":
            kept[name] = np.concatenate([kept[name], extra[name]])
        for name in "plans", "how_good":
            kept[name] = np.concatenate([kept[name], kept[name][extra["of"]]])
    kept["moves"], kept["odds"] = label(row, view, force)
    if not as_before:
        for name in "moves", "odds":
            kept[name] = np.concatenate([kept[name], extra[name]])
        mixed = np.random.default_rng([67, 1]).permutation(len(kept["row"]))
        kept = {name: v[mixed] for name, v in kept.items()}
    return kept, count


def at_the_moment(flips, row, view, force, label, tools):
    """Extra rows around the exact press of the flips whose row is kept. Where the player still waited, force changes, so that
    the stored row doesn't press. of: the number of the kept play that each extra row comes from."""
    f, v, raw, others, pads = (np.concatenate(x) for x in zip(*flips))
    place = np.full(force.shape, -1)
    place[row, view] = np.arange(len(row))
    some = np.flatnonzero(place[f, v] >= 0)
    f, v, raw, others, pads = (x[some] for x in (f, v, raw, others, pads))
    own, other = (np.where((v == k)[:, None, None], raw[:, :, 10:36], raw[:, :, 36:62]) for k in (0, 1))
    moves, odds = label(f, v, force)
    boost = (odds * (tools.table[moves, 6] > .5)).sum(1) / odds.sum(1)
    late, who, press, car, ball, opponent, moves, odds = tools.exact(own, raw[:, :, :9], other, boost)
    force[f[late], v[late]] = 0
    waits = np.zeros_like(force)
    x, about = raw[who, 0], np.empty((len(who), 98), np.float16)
    x[:, :9] = ball
    for k in 0, 1:
        m = v[who] == k
        x[m, 10 + 26 * k:36 + 26 * k], x[m, 36 - 26 * k:62 - 26 * k] = car[m], opponent[m]
        flags = np.tile(np.float32([0, 1, 0, 0]), (m.sum(), 1)), others[who[m]]  # in the air, with a flip left and the button up
        about[m] = inputs(x[m], flags if k == 0 else flags[::-1], pads[who[m]], k)
    wait, up = ~press, label(f, v, waits)
    moves[wait], odds[wait] = up[0][who[wait]], up[1][who[wait]]
    return {"inputs": about, "moves": moves, "odds": odds, "row": f[who].astype(np.int32), "perspective": v[who].astype(np.uint8),
            "of": place[f, v][who]}
