"""The exact moment, place and direction of a flip.

A row holds a car as it was up to a tenth of a second ago, and the ball at a moment of its own. So the row before a flip
shows a place where the player hadn't pressed yet. People's own flicks, played again in the simulator from that row, give
the ball 120 units a second instead of 501, and a bot that learns such rows by heart still flicks badly.

exact() plays each flip again from the row before it: with the press after 0 to 20 ticks, in several directions, with the
ball a few ticks older or younger. If one of them follows the next three rows closely, the states around its press become
extra rows: 4 and 2 ticks before the press, at it and 2 ticks after with the flip as their label, 11 and 8 ticks before it
without. They are places in which this player's car really was, and hold nothing that is only known later.

About 15 ms a flip. 6 in 10 flips near the ball are followed closely enough, the others give no extra rows.
"""
import numpy as np
import RocketSim as rs

import bc_loader as L

PRESSED, NOT_YET = (-4, -2, 0, 2), (-11, -8)  # ticks from the press
WAITS, SIDES, SLIPS = range(0, 21, 2), (-36, -18, 0, 18, 36), (-6, -3, 0, 3)  # ticks, degrees, ticks
WINDOWS = [range(8 * h + 4, 8 * h + 17, 2) for h in range(3)]  # ticks after the first row at which each of the next three may have been taken
CLOSE, LONGEST = 25, 20  # the largest misfit, and the longest wait, of a flip that is used
LATE = 5  # ticks. With a longer wait the stored row shows a place where the player still waited
TOP = 12
UNITS = np.float32([1] * 3 + [10] * 3 + [1000] * 3)  # of a shard: units, tenths of a unit a second, thousandths of a radian a second
# How often people use each move that flips, in thousandths, in public games. From row 159, 222, 238 and 266 of the action table on.
USUAL = {159: (7, 2, 1, 3, 2, 3, 2, 1, 2, 4, 4, 2, 2, 2, 2, 4, 60, 3, 2, 3, 5, 3, 2, 4, 4, 4, 2, 3, 2, 4, 2),
         222: (45, 1, 4, 9, 2, 5, 15, 6, 28, 50, 17, 26, 22, 14, 19, 34, 21, 16, 16, 38, 34, 3, 4, 1, 2, 3, 61, 1, 2, 19),
         266: (39, 6, 120, 6, 3, 5, 152, 6)}


class Moves:
    """The flips among the 279 moves."""

    def __init__(self, table=None):
        t = L.load_action_table() if table is None else table
        side = np.clip(t[:, 3] + t[:, 4], -1, 1)  # yaw and roll together, as the game adds them up for a flip
        self.way, self.boost, self.usual = np.degrees(np.arctan2(side, -t[:, 2])), t[:, 6] > .5, np.zeros(len(t))
        for first, share in USUAL.items():
            self.usual[first:first + len(share)] = share
        flips = (t[:, 5] > .5) & (np.abs(t[:, 2:5]).max(1) > .45) & (np.hypot(side, t[:, 2]) > .1)
        assert ((self.usual > 0) == flips).all(), "USUAL doesn't fit the action table"

    def label(self, way, boost):
        """Moves [n, 12] that flip this way (degrees, 0 = forward, 90 = right), with boost this likely, and their odds."""
        off = (self.way - np.asarray(way)[:, None] + 180) % 360 - 180
        boost = np.asarray(boost)[:, None]
        q = self.usual * np.exp(-.5 * (off / 14) ** 2) * np.where(self.boost, boost, 1 - boost).clip(.02)
        q /= q.sum(1, keepdims=True)
        moves = np.argsort(-q, 1, kind="stable")[:, :TOP]
        return moves.astype(np.int16), np.take_along_axis(q, moves, 1).astype(np.float16)


class Bench:
    """A car and the ball in the simulator, 120 ticks a second."""

    def __init__(self):
        L.init_sim()
        self.arena = rs.Arena(rs.GameMode.SOCCAR, tick_rate=120)
        self.car = self.arena.add_car(rs.Team.BLUE)

    def put(self, car, ball):
        """The car in the air after a jump, with a flip left. car: place, speed, spin, axes, boost. ball: place, speed, spin."""
        c, b, v = car.tolist(), ball.tolist(), rs.Vec
        s = self.car.get_state()
        s.pos, s.vel, s.ang_vel = v(*c[:3]), v(*c[3:6]), v(*c[6:9])
        s.rot_mat = rs.RotMat(v(*c[9:12]), v(*c[12:15]), v(*c[15:18]))
        s.boost, s.flip_time, s.air_time, s.air_time_since_jump = c[18], 1., .2, .2
        s.has_jumped = True
        s.is_on_ground = s.is_jumping = s.has_double_jumped = s.has_flipped = s.is_flipping = s.is_demoed = False
        s.last_controls = rs.CarControls()  # else a press right away isn't one, if the path before stopped with the button down
        self.car.set_state(s)
        s = self.arena.ball.get_state()
        s.pos, s.vel, s.ang_vel = v(*b[:3]), v(*b[3:6]), v(*b[6:])
        self.arena.ball.set_state(s)

    def go(self, ticks, press, stick, boost):
        u = rs.CarControls()
        u.throttle, (u.pitch, u.yaw), u.jump, u.boost = 1., stick, press, boost
        self.car.set_controls(u)
        self.arena.step(ticks)

    def now(self):
        """Place, speed and spin of the car, and of the ball."""
        c, b = self.car.get_state(), self.arena.ball.get_state()
        return (*c.pos.as_tuple(), *c.vel.as_tuple(), *c.ang_vel.as_tuple(), *b.pos.as_tuple(), *b.vel.as_tuple(), *b.ang_vel.as_tuple())

    def axes(self):
        m = self.car.get_state().rot_mat
        return (*m.forward.as_tuple(), *m.right.as_tuple(), *m.up.as_tuple())


def stick(way, share=1.):
    """Pitch and yaw towards a direction."""
    way = np.radians(way)
    return float(-np.cos(way) * share), float(np.sin(way) * share)


def slipped(ball, ticks):
    return np.append(ball[:3] + ball[3:6] * (ticks / 120), ball[3:])


class Search:
    """Which wait, direction and slip of the ball follow the three rows after the first best."""

    def __init__(self, bench, car, ball, boost):
        """car [4, 19], ball [4, 9], in units, units a second and radians a second, boost in %."""
        self.bench, self.car, self.ball, self.boost, self.misfit = bench, car[0], ball[0], bool(boost), 9e9
        self.rows = np.concatenate([car[1:, :9], ball[1:]], 1)
        ahead, push = car[0, 9:11] / (np.linalg.norm(car[0, 9:11]) + 1e-6), car[2, 3:5] - car[0, 3:5]
        way = np.degrees(np.arctan2(push[1] * ahead[0] - push[0] * ahead[1], push @ ahead))
        self.look(WAITS[::2], [way], [0], [0.])
        self.look([t for t in WAITS if abs(t - self.wait) <= 4], [way], SLIPS, [0., 1.])
        self.look([t for t in WAITS if abs(t - self.wait) <= 2], [way + s for s in SIDES], [self.slip], [self.before])

    def look(self, waits, ways, slips, before):
        """before: how far the stick is pushed already while the player waits."""
        for wait in waits:
            for way in ways:
                for slip in slips:
                    for b in before:
                        misfit = self.follow(wait, way, slip, b)
                        if misfit < self.misfit:
                            self.misfit, self.wait, self.way, self.slip, self.before = misfit, wait, way, slip, b

    def follow(self, wait, way, slip, before):
        """How far this flip is from the three rows. It stops as soon as another one is known to be closer."""
        waiting, pressed = stick(way, before), stick(way)
        self.bench.put(self.car, slipped(self.ball, slip))
        states, misfit = {}, abs(slip) / 8
        for row, window in zip(self.rows, WINDOWS):
            for t in range(max(states, default=0), window[-1], 2):
                self.bench.go(2, wait <= t < wait + 8, pressed if t >= wait else waiting, self.boost)
                states[t + 2] = self.bench.now()
            s = np.array([states[t] for t in window]) - row
            misfit += (np.linalg.norm(s[:, 9:12] - s[:, :3], axis=1) / 25 + np.linalg.norm(s[:, 12:15], axis=1) / 150  # the ball, seen from the car, and its speed
                       + np.linalg.norm(s[:, 3:6], axis=1) / 150 + np.linalg.norm(s[:, 6:9], axis=1) / 1.5).min()  # the car's speed and spin
            if misfit >= self.misfit:
                break
        return misfit

    def moments(self):
        """[(ticks from the press, car [18], ball [9])], those that don't lie before the first row."""
        at, waiting, out = 0, stick(self.way, self.before), []
        self.bench.put(self.car, slipped(self.ball, self.slip))
        for ticks in NOT_YET + PRESSED:
            t = self.wait + ticks
            if t < 0:
                continue
            if t > at:
                self.bench.go(t - at, False, waiting, self.boost)
                at = t
            now = self.bench.now()
            out.append((ticks, now[:9] + self.bench.axes(), now[9:]))
        return out


_tools = None


def exact(car, ball, other, boost):
    """Extra rows for n flips.

    car, other [n, 4, 26], ball [n, 4, 9]: rows f to f + 3 of a shard, in its units, after bc_loader.fix_orientation. f is
    the last row before the body shows the push of the flip. boost [n]: the label's odds of boost at f.

    late [n]: the press at f must go, because the player still waited there.
    who [m]: the flip each extra row belongs to. press [m]: its label is the flip, else it is f's label with the button up.
    car, other [m, 26], ball [m, 9]: the bodies at that moment, in the same units. What a body doesn't show (boost,
    counters, ...) is f's.
    moves, odds [m, 12]: the label, where press is true.
    """
    global _tools
    if _tools is None:
        _tools = Bench(), Moves()
    bench, moves = _tools
    car, ball, other, boost = (np.asarray(v, np.float32) for v in (car, ball, other, boost))
    late, found = np.zeros(len(car), bool), []
    for i in range(len(car)):
        body = np.concatenate([car[i, :, :9] / UNITS, car[i, :, 9:18], car[i, :, 18:19] / 2.55], 1).astype(np.float64)
        s = Search(bench, body, (ball[i, :, :9] / UNITS).astype(np.float64), boost[i] > .5)
        if s.misfit < CLOSE and s.wait < LONGEST:
            late[i] = s.wait >= LATE
            found += [(i, ticks in PRESSED, s.way, s.wait + ticks, *bodies) for ticks, *bodies in s.moments()]
    who, press, way, ticks, bodies, balls = (np.array([f[k] for f in found]) for k in range(6))
    if not found:
        who, bodies, balls, way = np.zeros(0, int), np.zeros((0, 18)), np.zeros((0, 9)), np.zeros(0)
    cars, others = car[who, 0], other[who, 0]
    cars[:, :9], cars[:, 9:18] = bodies[:, :9] * UNITS, bodies[:, 9:]
    others[:, :3] += others[:, 3:6] / 10 * (ticks[:, None] / 120) * (others[:, 24:25] < .5)  # goes on as it did
    ids, odds = moves.label(way, boost[who])
    return late, who, press.astype(bool), cars, (balls * UNITS).astype(np.float32), others, ids, odds
