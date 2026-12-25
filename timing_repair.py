"""Move replay cars and the ball on to the moment their row stands for.

A row of a v2-15hz shard holds the last car bodies the replay had received. They are
about 1 to 12 ticks old, by a different amount in every row, while live play is always
up to date. repair() recovers how old each body is, then drives the car on from there
in RocketSim under the controls labelled for the two rows before. The ball is a few
ticks old too, so it moves on by its own age. Moving only the cars puts them about
2 ticks ahead of the ball.

The player who saved a replay has their own inputs recorded at once, while their car comes
back from the server 7 to 17 ticks later. Their jump, dodge and boost flags are moved back
by whole rows to where their car shows them, and so are the labels made from those flags.

A shard's row times can be too short, because the export lost some. If every spacing is short
by the same share, the bodies' own travel shows it and row_clock() puts it back.

A row never uses its own label or a later state. Placing rows on an even 15 Hz grid uses
the row spacing (dt) of up to 20 rows either side, and row_clock() one factor per replay.
"""
import numpy as np
import RocketSim as rs

import bc_loader as L

VERSION = 4  # 2: the ball's age too. 3: inputs that were recorded before their car. 4: row times that are too short
CARS = (10, 36)
MAX_ROLL = 16  # ticks, two decisions
AGES = np.arange(0, 16, .25)
FLAGS = slice(19, 23)  # of a car's 26 columns: jump, dodge and double-jump counters, boost flag


def frame_ticks(dt):
    """Ticks between replay frames. Rows are spaced by whole numbers of frames."""
    spacing = dt[(dt > .02) & (dt < .2)] * 120
    if not len(spacing):
        return 4.0
    step = np.arange(3.6, 6.3, .02)
    frames = spacing[:, None] / step
    error = np.median(np.abs(frames - np.round(frames)) * step, 0) + .03 * (6.3 - step)
    return float(step[error.argmin()])


def row_offsets(dt, window=20):
    """Ticks from the frame each row shows to the row's place on the even 15 Hz grid."""
    spacing = dt[(dt > 0) & (dt < .2)] * 120
    step = spacing.mean() if len(spacing) else 8  # 8, unless every time is off by the same share
    step = 8 if abs(step - 8) < .08 else step
    behind = np.arange(len(dt)) * step - np.cumsum(dt) * 120
    near = np.lib.stride_tricks.sliding_window_view(np.pad(behind, window, mode="edge"), 2 * window + 1)
    return np.clip(behind - near.min(1), 0, 8)


def travel_ticks(car):
    """Time from each row's body to the one before, as arc length over speed, and where that can be trusted."""
    v = car[:, 3:6] / 10
    speed = np.linalg.norm(v, axis=1)
    chord = np.linalg.norm(np.diff(car[:, :3], axis=0), axis=1)
    mean = (speed[1:] + speed[:-1]) / 2
    cos = np.clip((v[1:] * v[:-1]).sum(1) / np.maximum(speed[1:] * speed[:-1], 1), -1, 1)
    half = np.arccos(cos) / 2
    arc = chord * np.where(half > 1e-3, half / np.sin(np.maximum(half, 1e-3)), 1)
    return np.r_[0, arc / np.maximum(mean, 1) * 120], np.r_[False, (mean > 300) & (chord < 450) & (cos > .7)]


def clock_factor(rows):
    """Time that really passed between rows, over the time stored. 1.00 when the clock is right.

    The real time is each body's arc length over speed from one of its updates to the next.
    """
    now, passed, stored = np.cumsum(rows[:, 69].astype(np.float64)) * 120, 0, 0
    for x in (rows[:, :9], rows[:, 10:28], rows[:, 36:54]):
        new = np.flatnonzero(np.r_[True, (x[1:] != x[:-1]).any(1)])
        ticks, trusted = travel_ticks(x[new].astype(np.float64))
        gap = np.diff(now[new], prepend=now[0])
        trusted &= (gap > 0) & (gap < 30)
        passed += ticks[trusted].sum()
        stored += gap[trusted].sum()
    return passed / stored / .999 if stored > 5000 else 1.


def row_clock(rows, check=1200):
    """Seconds between rows, corrected if one factor explains the motion better than the stored times.

    It does when every spacing is short by the same share. Time lost with single frames does
    not fit one factor, and does little harm to the ages, so those times stay as stored.
    """
    dt, factor = rows[:, 69].astype(np.float64), clock_factor(rows)
    if abs(factor - 1) < .012:
        return dt
    moving = np.convolve(np.linalg.norm(rows[:, 3:6], axis=1) > 3000, np.ones(check), "valid")
    s = slice(int(moving.argmax()), int(moving.argmax()) + check)
    ball, frame = rows[s, :9].astype(np.float64), frame_ticks(dt)
    fit = [body_ages(ball, dt[s] * f, frame * f, frame * f, fit=True)[1] for f in (1, factor)]
    return dt * factor if fit[1] > fit[0] + .02 else dt


def body_ages(car, dt, frame, oldest=16, sigma=.45, fit=False):
    """Ticks from each stored body to the frame its row shows.

    A forward filter over possible ages. Distance over speed gives the time between two
    bodies, and a new body cannot be older than the frame the previous row showed, or
    than oldest ticks. fit=True also returns how well the times suit the motion (mean log
    likelihood per new body).
    """
    now = np.cumsum(dt) * 120
    same = np.r_[False, (car[1:, :18] == car[:-1, :18]).all(1)]
    ticks, trusted = travel_ticks(car)
    p = (AGES < 2 * frame) + 1e-6
    p = p / p.sum()
    seen, out, score, scored = now[0], np.empty(len(car)), 0, 0
    out[0] = p @ AGES
    for t in range(1, len(car)):
        if not same[t]:
            q = (AGES < min(now[t] - now[t - 1], oldest) + .25) + 1e-6
            if trusted[t]:
                expected = AGES + (now[t] - seen) - ticks[t]
                z = (AGES[:, None] - expected[None]) / (sigma + .03 * ticks[t])
                q = q / q.sum() * ((np.exp(-.5 * z ** 2) + 2e-3) @ p)
                score, scored = score + np.log(q.sum() / (sigma + .03 * ticks[t])), scored + 1
            p, seen = q / q.sum(), now[t]
        out[t] = min(now[t] - seen + p @ AGES, 24)
    return (out, score / max(scored, 1)) if fit else out


def input_lead(car, dt, age):
    """Ticks by which a player's inputs run ahead of their car: 0, or 7 to 17 for the player who saved the replay.

    From take-offs: the row where the jump counter goes up, against the moment the car's
    height says it left the floor. The two kinds of player never overlap (252 checked).
    """
    now, count = np.cumsum(dt) * 120, np.round(car[:, 19])
    new = np.r_[True, (car[1:, :18] != car[:-1, :18]).any(1)]
    found = []
    for i in np.flatnonzero((np.diff(count) > 0) & (count[1:] % 2 == 1)) + 1:
        if i < 3 or i > len(car) - 5 or (car[i - 2:i, 2] > 18.5).any() or car[i - 1, 17] < .99:
            continue
        up = next((j for j in range(i, i + 4) if new[j] and car[j, 5] > 2000), None)
        if up is not None and 0 < car[up, 2] - 17 < 90:
            # A held jump leaves at 292 uu/s and gains 808 uu/s2.
            air = (np.sqrt(292 ** 2 + 1616 * (car[up, 2] - 17)) - 292) / 808 * 120
            found.append(now[up] - age[up] - air - now[i])
    lead = np.median(found) + 5 if len(found) >= 3 else 0
    return float(lead) if lead > 3.5 else 0.


def later(x, n):
    """Rows [T,...] moved n rows later."""
    return np.concatenate((np.repeat(x[:1], n, 0), x[:-n])) if n else x


def label_rows(ids, table, n):
    """How many rows back each label must come from when the inputs of its player ran n rows early.

    Only labels that press jump or change the boost come from the flags. The rest were
    read off the car's motion, and stay.
    """
    if not n:
        return np.zeros(len(ids), np.int8)
    u = np.where((ids < 279)[:, None], table[np.minimum(ids, 278)], 0)
    old = later(u, n)
    moved = (u[:, 5] > .5) | (old[:, 5] > .5) | (u[:, 6] != old[:, 6])
    moved[:n] = False
    return np.where(moved & (later(ids, n) < 279), n, 0).astype(np.int8)


def coast(car, ticks):
    """Simple motion: constant spin, and gravity when clear of the floor and walls."""
    out = car.copy()
    move = (ticks > 0) & np.any(car[:, :3] != 0, 1)
    c, s = out[move], ticks[move] / 120
    p, v, w = c[:, :3], c[:, 3:6] / 10, c[:, 6:9] / 1000
    clear = (p[:, 2] > 40) & (np.abs(p[:, 0]) < 3900) & (np.abs(p[:, 1]) < 4900)
    g = np.where(clear, -650., 0.)
    p = p + v * s[:, None]
    p[:, 2] = np.maximum(p[:, 2] + .5 * g * s * s, 17)
    v[:, 2] += g * s
    # Rotation by spin * time (Rodrigues).
    angle = np.linalg.norm(w, axis=1) * s
    k = w * s[:, None] / np.maximum(angle, 1e-9)[:, None]
    K = np.zeros((len(k), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K -= K.transpose(0, 2, 1)
    R = np.eye(3) + np.sin(angle)[:, None, None] * K + (1 - np.cos(angle))[:, None, None] * K @ K
    axes = np.einsum("nij,nkj->nki", R, c[:, 9:18].reshape(-1, 3, 3)).reshape(-1, 9)
    out[move, :18] = np.c_[p, v * 10, c[:, 6:9], axes]
    return out


class Roller:
    """Drives one car on for a few ticks. Never jumps."""

    def __init__(self, config):
        self.arena = rs.Arena(rs.GameMode.SOCCAR)
        self.car = self.arena.add_car(rs.Team.BLUE, config)
        self.ball = self.arena.ball.get_state()
        self.ball.pos, self.ball.vel = rs.Vec(0, 0, 1900), rs.Vec(0, 0, 0)

    def __call__(self, car, wheels_down, plan):
        """car: one shard-unit body plus boost [19]. plan: [(ticks, controls), ...], oldest first."""
        s = self.car.get_state()
        s.pos, s.vel = rs.Vec(*car[:3]), rs.Vec(*(car[3:6] / 10))
        s.ang_vel, s.rot_mat = rs.Vec(*(car[6:9] / 1000)), rs.RotMat(*car[9:18])
        s.boost = car[18] / 2.55 + 5
        s.is_on_ground, s.is_demoed = wheels_down, False
        # Off the ground, no jump or flip is left to use.
        s.has_jumped = s.has_flipped = not wheels_down
        s.is_jumping = s.is_flipping = s.has_double_jumped = False
        s.flip_time, s.air_time, s.air_time_since_jump = 1, 0 if wheels_down else .5, 0 if wheels_down else 2
        self.car.set_state(s)
        self.arena.ball.set_state(self.ball)
        for ticks, u in plan:
            if ticks > 0:
                c = rs.CarControls()
                c.throttle, c.steer, c.pitch, c.yaw, c.roll = map(float, u[:5])
                c.boost, c.handbrake = bool(u[6]), bool(u[7])
                self.car.set_controls(c)
                self.arena.step(int(ticks))
        s = self.car.get_state()
        return np.r_[s.pos.as_tuple(), np.multiply(s.vel.as_tuple(), 10), np.multiply(s.ang_vel.as_tuple(), 1000),
                     s.rot_mat.as_numpy().reshape(-1)]


def repair(rows, controls, mechanics, rollers, dt=None):
    """One replay's rows [T,70], in true orientation, with each car (and the ball) brought up to date.

    controls [T,2,8] are the labelled inputs, mechanics and rollers one Reconstructor
    output and one Roller per car. dt: row_clock(rows), if known.
    """
    a = np.asarray(rows, np.float64)
    out = a.copy()
    if len(a) < 3:
        return out.astype(np.float32)
    dt, offset = row_clock(a) if dt is None else dt, row_offsets(a[:, 69])
    frame = frame_ticks(dt)
    s = (body_ages(a[:, :9], dt, frame, frame) + offset) / 120  # every frame has a new ball
    fall = 650 * s * (a[:, 2] > 100)
    out[:, :3] += a[:, 3:6] / 10 * s[:, None]
    out[:, 2] = np.maximum(out[:, 2] - fall * s / 2, 92.75)
    out[:, 5] -= fall * 10
    for k, o in enumerate(CARS):
        car, m = a[:, o:o + 26], mechanics[k]
        age = body_ages(car, dt, frame) + offset
        simple = coast(car, age)
        out[:, o:o + 26] = simple
        ticks = np.rint(age).astype(int)
        hit = np.r_[False, np.linalg.norm(np.diff(car[:, 3:6], axis=0), axis=1) > 6000]
        busy = (m[:, L.FIELDS.index("jump_active")] > .5) | (m[:, L.FIELDS.index("dodge_active")] > .5)
        roll = L.usable(car) & (ticks >= 1) & (ticks <= MAX_ROLL) & ~busy & ~hit
        roll[:2] = False
        for i in np.flatnonzero(roll):
            plan = (ticks[i] - 8, controls[i - 2, k]), (min(ticks[i], 8), controls[i - 1, k])
            body = rollers[k](car[i, :19], bool(m[i, 0] > .5), plan)
            # A bump, or a contact the simulator sees differently, ends far from the simple move.
            if np.linalg.norm(body[:3] - simple[i, :3]) < 60:
                out[i, o:o + 18] = body
    return out.astype(np.float32)


_tools = None


def fix_replays(job):
    """Worker: whole replays in. Repaired rows and mechanics [n,60] out, both FP16, and how many
    rows back each label must come from [n,2].

    job: stored rows [n,70], labelled action ids [n,2] (above 278 means no label) and each
    replay's (length, car bodies, events). Rows come back in the shards' own orientation
    convention, so bc_loader reads them as usual. The handbrake comes from the replay's
    events, because the IDM's is wrong more often than right.
    """
    global _tools
    if _tools is None:
        _tools = L.Reconstructor(), {}, L.load_action_table()
    reconstruct, rollers, table = _tools
    stored, ids, replays = job
    rows, mechanics = np.empty_like(stored), np.empty((len(stored), 60), np.float16)
    back = np.zeros((len(stored), 2), np.int8)
    start = 0
    for length, bodies, events in replays:
        s = slice(start, start + length)
        a = L.fix_orientation(stored[s].astype(np.float32))
        handbrake = L.handbrakes(a, events)
        label, dt = ids[s].copy(), row_clock(a)
        frame = frame_ticks(dt)
        for k, o in enumerate(CARS):
            n = round(input_lead(a[:, o:o + 26].astype(np.float64), dt, body_ages(a[:, o:o + 26], dt, frame)) / 8)
            a[:, o:o + 26][:, FLAGS] = later(a[:, o:o + 26][:, FLAGS], n)
            handbrake[:, k] = later(handbrake[:, k], n)
            back[s, k] = label_rows(label[:, k], table, n)
            label[:, k] = label[np.arange(length) - back[s, k], k]
        pair = []
        for b in bodies:
            name = reconstruct.templates.get(b, "OCTANE")
            if name not in rollers:
                rollers[name] = Roller(getattr(rs.CarConfig, name))
            pair.append(rollers[name])
        fixed = repair(a, controls(table, label, handbrake), reconstruct(a, bodies)[:2], pair, dt)
        rows[s] = L.fix_orientation(fixed)  # its own inverse
        fixed = L.fix_orientation(rows[s].astype(np.float32))
        mechanics[s] = np.column_stack(reconstruct(fixed, bodies, handbrake=handbrake))
        start += length
    return rows, mechanics, back


def controls(table, ids, handbrake):
    """[n,2,8] labelled controls, neutral where there is no label."""
    u = table[np.minimum(ids, 278)] * (ids < 279)[..., None]
    u[..., 7] = handbrake > .5
    return u
