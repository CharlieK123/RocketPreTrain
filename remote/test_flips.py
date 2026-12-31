"""Hold flips.py against flips whose press, direction and place are known: played in the simulator, then seen as a replay sees them."""
import sys
import unittest
from pathlib import Path

import numpy as np
import RocketSim as rs

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import bc_loader as L  # noqa: E402
import flips  # noqa: E402

N = 60


def play(rng):
    """A car under a falling ball that jumps, waits and flips.

    Returns rows f to f + 3 of car and ball in shard units, the ticks from row f's car to the press, the direction, and the
    speed that the ball gained.
    """
    arena = rs.Arena(rs.GameMode.SOCCAR, tick_rate=120)
    car = arena.add_car(rs.Team.BLUE)
    turn, speed, tilt = rng.uniform(-np.pi, np.pi), rng.uniform(500, 1500), rng.uniform(-.2, .2)
    ahead, side = np.array([np.cos(turn), np.sin(turn), 0]), np.array([-np.sin(turn), np.cos(turn), 0])
    s = car.get_state()
    s.pos, s.vel, s.boost = rs.Vec(*(rng.uniform(-2000, 2000, 2)), 17), rs.Vec(*(ahead * speed)), 60.
    s.rot_mat = rs.RotMat(rs.Vec(*ahead), rs.Vec(*side), rs.Vec(0, 0, 1))
    car.set_state(s)
    b = arena.ball.get_state()
    b.pos = rs.Vec(*(np.array(s.pos.as_tuple()) + ahead * rng.uniform(60, 140) + side * rng.uniform(-40, 40) + [0, 0, rng.uniform(150, 230)]))
    b.vel = rs.Vec(*(ahead * speed + [0, 0, 100]))
    arena.ball.set_state(b)
    way, press, boost = rng.uniform(-180, 180) if rng.random() < .3 else rng.uniform(-45, 45), int(rng.integers(20, 50)), bool(rng.random() < .5)
    states = []
    for t in range(press + 45):
        c = rs.CarControls()
        c.throttle, c.boost = 1., boost
        c.jump = t < 14 or press <= t < press + 8
        c.pitch, c.yaw = flips.stick(way) if t >= press else (tilt, 0.)
        states.append(read(arena, car))
        car.set_controls(c)
        arena.step(1)
    # A replay's rows: 8 ticks apart, the car 0 to 9 ticks old, the ball up to 4 ticks more or less.
    age, slip = int(rng.integers(0, 10)), int(rng.integers(-4, 5))
    first = press - int(rng.integers(0, 8)) + age  # the last row that can't show the flip yet
    rows = first + 8 * np.arange(4)
    cars, balls = (np.array([states[t][k] for t in rows - age + d]) for k, d in ((0, 0), (1, slip)))
    v = [np.array(states[t][1][3:6]) / 10 for t in (press, press + 32)]
    return cars, balls, press - (first - age), way, boost, np.linalg.norm(v[1]) - np.linalg.norm(v[0])


def read(arena, car):
    s, b = car.get_state(), arena.ball.get_state()
    m, c = s.rot_mat, np.zeros(26)
    c[:19] = np.r_[s.pos.as_tuple(), s.vel.as_tuple(), s.ang_vel.as_tuple(), m.forward.as_tuple(), m.right.as_tuple(), m.up.as_tuple(), s.boost * 2.55]
    c[:9] *= flips.UNITS
    return c, np.r_[b.pos.as_tuple(), b.vel.as_tuple(), b.ang_vel.as_tuple()] * flips.UNITS


def gain(car, ball, way, boost):
    """The speed that the ball gains within 32 ticks when the flip begins right in this state."""
    bench = flips.Bench()
    bench.put(np.r_[car[:9] / flips.UNITS, car[9:18], car[18] / 2.55].astype(float), (ball / flips.UNITS).astype(float))
    before = np.linalg.norm(bench.now()[12:15])
    bench.go(8, True, flips.stick(way), bool(boost))
    bench.go(24, False, flips.stick(way), bool(boost))
    return np.linalg.norm(bench.now()[12:15]) - before


class Flips(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        L.init_sim()
        rng = np.random.default_rng(5)
        cls.car, cls.ball, cls.wait, cls.way, cls.boost, cls.gained = (np.array(v) for v in zip(*(play(rng) for _ in range(N))))
        cls.other = np.zeros_like(cls.car)
        cls.other[:, :, :3], cls.other[:, :, 3:6], cls.other[:, :, 9], cls.other[:, :, 17] = [900, 0, 17], [0, 12000, 0], 1, 1
        cls.out = flips.exact(cls.car, cls.ball, cls.other, cls.boost)

    def test_finds_the_moment_and_the_direction(self):
        late, who, press, car, ball, other, moves, odds = self.out
        used = np.unique(who)
        self.assertGreater(len(used), .8 * N)
        table = L.load_action_table()
        side = np.clip(table[:, 3] + table[:, 4], -1, 1)
        way = np.degrees(np.arctan2(side, -table[:, 2]))
        first = [np.flatnonzero((who == i) & press)[0] for i in used]
        off = np.abs((way[moves[first, 0]] - self.way[used] + 180) % 360 - 180)
        self.assertLess(np.median(off), 15)
        clear = np.abs(self.wait - flips.LATE)[used] > 3
        self.assertGreater((late == (self.wait >= flips.LATE))[used][clear].mean(), .85)
        # The same flip begun in the last but one row of each, the moment of the press, against what the ball really gained.
        hits = used[self.gained[used] > 200]
        at = [np.flatnonzero((who == i) & press)[-2] for i in hits]
        found = [gain(car[j], ball[j], self.way[i], self.boost[i]) for i, j in zip(hits, at)]
        stored = [gain(self.car[i, 0], self.ball[i, 0], self.way[i], self.boost[i]) for i in hits]
        print(f"{len(used)} of {N} used, direction off by {np.median(off):.0f} degrees. {len(hits)} hits: the ball gains "
              f"{np.mean(self.gained[hits]):.0f}, from the moment found {np.mean(found):.0f}, from the stored row {np.mean(stored):.0f}")
        self.assertGreater(len(hits), 15)
        self.assertGreater(np.mean(found), .8 * np.mean(self.gained[hits]))

    def test_shapes_and_labels(self):
        late, who, press, car, ball, other, moves, odds = self.out
        m = len(who)
        self.assertEqual([v.shape for v in self.out], [(N,), (m,), (m,), (m, 26), (m, 9), (m, 26), (m, 12), (m, 12)])
        self.assertEqual((moves.dtype, odds.dtype, late.dtype, press.dtype), (np.int16, np.float16, bool, bool))
        table = L.load_action_table()
        self.assertTrue((table[moves[press], 5] > .5).all())
        self.assertTrue((odds.astype(np.float32).sum(1) > .8).all())
        boosts = (odds * (table[moves, 6] > .5)).sum(1) / odds.astype(np.float32).sum(1)
        self.assertGreater(boosts[press & self.boost[who]].min(), .8)
        self.assertLess(boosts[press & ~self.boost[who]].max(), .2)
        # Pressed at -4, -2, 0 and 2 ticks, not yet at -11 and -8, and never before the stored row.
        self.assertTrue((np.bincount(who[press], minlength=N) <= 4).all())
        self.assertTrue((np.bincount(who[~press], minlength=N) <= 2).all())
        self.assertTrue(np.isfinite(car).all() and np.isfinite(ball).all())
        # The axes stay a rotation, the boost is the row's, the other car drove on: 1,200 units a second.
        axes = car[:, 9:18].reshape(-1, 3, 3)
        self.assertLess(np.abs(axes @ axes.transpose(0, 2, 1) - np.eye(3)).max(), 1e-3)
        self.assertTrue((car[:, 18:] == self.car[who, 0, 18:].astype(np.float32)).all())
        self.assertTrue((other[:, 1] >= 0).all() and (other[:, 1] <= 1200 * 26 / 120).all())

    def test_leaves_out_what_no_flip_explains(self):
        rng = np.random.default_rng(6)
        car = self.car + 0.
        car[:, 1:, :2] += rng.uniform(300, 600, (N, 1, 2))  # rows after a jump in the recording
        car[:, 1:, 6:9] += rng.uniform(3000, 5000, (N, 1, 3))
        late, who, *_ = flips.exact(car[:20], self.ball[:20] + 0., self.other[:20], self.boost[:20])
        self.assertLess(len(np.unique(who)), 3)
        late, who, press, car, ball, other, moves, odds = flips.exact(*(v[:0] for v in (self.car, self.ball, self.other, self.boost)))
        self.assertEqual((len(late), len(who), car.shape, ball.shape, moves.shape), (0, 0, (0, 26), (0, 9), (0, 12)))

    def test_a_blown_up_car_stays(self):
        other = self.other + 0.
        other[:, :, 24] = 1
        out = flips.exact(self.car[:8], self.ball[:8], other[:8], self.boost[:8])
        self.assertTrue((out[5] == other[out[1], 0].astype(np.float32)).all())


if __name__ == "__main__":
    unittest.main()
