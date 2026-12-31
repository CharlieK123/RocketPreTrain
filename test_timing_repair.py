"""Check timing_repair.py on simulated driving, seen the way a replay shows it."""
import unittest

import numpy as np
import RocketSim as rs

import bc_loader as L
import timing_repair as R

ROWS = 600


def drive(seed):
    """Every tick's bodies [ticks,2,18] in shard units, and the controls held in each row [ROWS+4,2,8]."""
    rng, arena = np.random.default_rng(seed), rs.Arena(rs.GameMode.SOCCAR)
    cars = [arena.add_car(t, rs.CarConfig.OCTANE) for t in (rs.Team.BLUE, rs.Team.ORANGE)]
    arena.reset_kickoff(seed)
    bodies, held, u = [], np.zeros((ROWS + 4, 2, 8), np.float32), np.zeros((2, 8), np.float32)
    for row in range(len(held)):
        for k, car in enumerate(cars):
            if rng.random() < .15:
                u[k] = 1, rng.choice([-1, 0, 0, 1]), rng.choice([-1, 0, 1]), 0, 0, rng.random() < .3, rng.random() < .5, 0
                u[k, 3] = u[k, 1]
            s, c = car.get_state(), rs.CarControls()
            s.boost = 100
            car.set_state(s)
            c.throttle, c.steer, c.pitch, c.yaw, c.roll = map(float, u[k, :5])
            c.jump, c.boost, c.handbrake = map(bool, u[k, 5:])
            car.set_controls(c)
        held[row] = u
        for _ in range(8):
            now = []
            for car in cars:
                s = car.get_state()
                now.append(np.r_[s.pos.as_tuple(), np.multiply(s.vel.as_tuple(), 10),
                                 np.multiply(s.ang_vel.as_tuple(), 1000), s.rot_mat.as_numpy().ravel()])
            bodies.append(now)
            arena.step(1)
    return np.array(bodies), held


def record(bodies, shown, dt):
    """Rows [ROWS,70] that show each car's body from tick shown [ROWS,2]."""
    a = np.zeros((ROWS, 70))
    a[:, 2], a[:, 69] = 92.75, dt
    for k, o in enumerate(R.CARS):
        a[:, o:o + 18], a[:, o + 18] = bodies[shown[:, k], k], 255
    return a.astype(np.float16).astype(np.float32)


def errors(rows, bodies, ticks):
    """Position error in uu [ROWS,2] against the true bodies at these ticks."""
    return np.stack([np.linalg.norm(rows[:, o:o + 3] - bodies[ticks, k, :3], axis=1)
                     for k, o in enumerate(R.CARS)], 1)


class TestTimingRepair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        L.init_sim()
        cls.reconstruct = L.Reconstructor()
        cls.games = [drive(seed) for seed in range(4)]

    def repair(self, rows, controls):
        rollers = [R.Roller(rs.CarConfig.OCTANE) for _ in range(2)]
        return R.repair(rows, controls[:ROWS], self.reconstruct(rows, [23, 23])[:2], rollers)

    def test_late_bodies_are_brought_up_to_date(self):
        before, after = [], []
        for seed, (bodies, controls) in enumerate(self.games):
            rng = np.random.default_rng(seed)
            frames = np.arange(0, len(bodies) - 20, 4.2)
            frame = frames[np.searchsorted(frames, np.arange(ROWS) * 8)]  # first frame at or after the row
            dt = np.r_[1 / 15, np.diff(frame) / 120]
            shown = np.empty((ROWS, 2), int)
            for k in range(2):  # each car's body is sent about 12 times a second, on its own clock
                sent = np.r_[0, np.cumsum(rng.uniform(9, 11, ROWS)) + rng.uniform(0, 10)]
                shown[:, k] = sent[np.searchsorted(sent, frame, side="right") - 1]
            rows = record(bodies, shown, dt)
            place = np.rint(frame + R.row_offsets(dt)).astype(int)
            before.append(errors(rows, bodies, place)[3:])
            after.append(errors(self.repair(rows, controls), bodies, place)[3:])
        before, after = np.concatenate(before), np.concatenate(after)
        print(f"\nPosition error, stored {before.mean():.1f} uu, repaired {after.mean():.1f} uu; "
              f"95th percentile {np.percentile(before, 95):.0f} and {np.percentile(after, 95):.0f}")
        self.assertLess(after.mean(), before.mean() / 3)
        self.assertLess(np.percentile(after, 95), np.percentile(before, 95) / 2)

    def test_a_row_never_uses_later_bodies_or_its_own_label(self):
        bodies, controls = self.games[0]
        ticks = np.repeat(np.arange(ROWS)[:, None] * 8, 2, 1) - np.random.default_rng(0).integers(0, 9, (ROWS, 2))
        rows, cut = record(bodies, np.maximum(ticks, 0), np.full(ROWS, 1 / 15)), 300
        changed, other = rows.copy(), controls.copy()
        changed[cut + 1:, :62] = rows[:ROWS - cut - 1, :62]
        other[cut:] = 0
        a, b = self.repair(rows, controls), self.repair(changed, other)
        np.testing.assert_array_equal(a[:cut + 1], b[:cut + 1])


if __name__ == "__main__":
    unittest.main()
