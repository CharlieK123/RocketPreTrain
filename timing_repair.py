"""Move replay cars on to the moment their row stands for.

A row of a v2-15hz shard holds the last car bodies the replay had received. They are
about 1 to 12 ticks old, by a different amount in every row, while live play is always
up to date. repair() recovers how old each body is, then drives the car on from there
in RocketSim under the controls labelled for the two rows before.

A row never uses its own label or a later state. Placing rows on an even 15 Hz grid uses
the row spacing (dt) of up to 20 rows either side.
"""
import numpy as np
import RocketSim as rs

import bc_loader as L

VERSION = 1
CARS = (10, 36)
MAX_ROLL = 16  # ticks, two decisions
AGES = np.arange(0, 16, .25)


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
    behind = np.arange(len(dt)) * 8 - np.cumsum(dt) * 120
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


def body_ages(car, dt, frame, sigma=.45):
    """Ticks from each stored body to the frame its row shows.

    A forward filter over possible ages. Distance over speed gives the time between two
    bodies, and a new body cannot be older than the frame the previous row showed.
    """
    now = np.cumsum(dt) * 120
    same = np.r_[False, (car[1:, :18] == car[:-1, :18]).all(1)]
    ticks, trusted = travel_ticks(car)
    p = (AGES < 2 * frame) + 1e-6
    p = p / p.sum()
    seen, out = now[0], np.empty(len(car))
    out[0] = p @ AGES
    for t in range(1, len(car)):
        if not same[t]:
            q = (AGES < now[t] - now[t - 1] + .25) + 1e-6
            if trusted[t]:
                expected = AGES + (now[t] - seen) - ticks[t]
                z = (AGES[:, None] - expected[None]) / (sigma + .03 * ticks[t])
                q = q * ((np.exp(-.5 * z ** 2) + 2e-3) @ p)
            p, seen = q / q.sum(), now[t]
        out[t] = min(now[t] - seen + p @ AGES, 24)
    return out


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


def repair(rows, controls, mechanics, rollers):
    """One replay's rows [T,70], in true orientation, with each car (and the ball) brought up to date.

    controls [T,2,8] are the labelled inputs, mechanics and rollers one Reconstructor
    output and one Roller per car.
    """
    a = np.asarray(rows, np.float64)
    out = a.copy()
    if len(a) < 3:
        return out.astype(np.float32)
    dt, frame, offset = a[:, 69], frame_ticks(a[:, 69]), row_offsets(a[:, 69])
    s = offset / 120
    out[:, :3] += a[:, 3:6] / 10 * s[:, None]
    out[:, 2] = np.maximum(out[:, 2] - 325 * s * s * (a[:, 2] > 100), 92.75)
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
    """Worker: whole replays in, repaired rows and mechanics [n,60] out, both FP16.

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
    start = 0
    for length, bodies, events in replays:
        s = slice(start, start + length)
        a = L.fix_orientation(stored[s].astype(np.float32))
        handbrake = L.handbrakes(a, events)
        pair = []
        for b in bodies:
            name = reconstruct.templates.get(b, "OCTANE")
            if name not in rollers:
                rollers[name] = Roller(getattr(rs.CarConfig, name))
            pair.append(rollers[name])
        fixed = repair(a, controls(table, ids[s], handbrake), reconstruct(a, bodies)[:2], pair)
        rows[s] = L.fix_orientation(fixed)  # its own inverse
        fixed = L.fix_orientation(rows[s].astype(np.float32))
        mechanics[s] = np.column_stack(reconstruct(fixed, bodies, handbrake=handbrake))
        start += length
    return rows, mechanics


def controls(table, ids, handbrake):
    """[n,2,8] labelled controls, neutral where there is no label."""
    u = table[np.minimum(ids, 278)] * (ids < 279)[..., None]
    u[..., 7] = handbrake > .5
    return u
