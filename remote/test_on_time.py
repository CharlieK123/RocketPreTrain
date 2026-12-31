"""Hold on_time.py against cars whose presses are known: driven in the simulator, then seen as in a replay, the body some rows behind the counters."""
import sys
import unittest
from pathlib import Path

import numpy as np
import RocketSim as rs

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import bc_loader as L  # noqa: E402
from on_time import on_time  # noqa: E402

ROWS = 40  # of each game
# In each game the button is down from one tick to the next, 8 ticks a row. A stick makes the second press a flip.
# Then the rows that should press if the body is on time.
GAMES = {"nothing": ((), []),
         "a jump, then a flip": (((80, 92, 0), (120, 124, -1)), [10, 11, 15]),
         "a long jump": (((80, 104, 0),), [10, 11, 12]),
         "a double jump": (((80, 88, 0), (128, 132, 0)), [10, 16]),
         "a flip two rows after the jump": (((80, 84, 0), (96, 100, -1)), [10, 12]),
         "a flip one row after the jump": (((80, 84, 0), (92, 96, -1)), [9, 11])}  # no row between them lets the button go, so it jumps a row earlier


def drive(presses):
    """What a replay whose bodies are on time shows of the car [ROWS, 26], and in which rows the button was pressed."""
    arena = rs.Arena(rs.GameMode.SOCCAR, tick_rate=120)
    car = arena.add_car(rs.Team.BLUE)
    s = car.get_state()
    s.pos, s.vel, s.rot_mat = rs.Vec(0, -2000, 17), rs.Vec(0, 500, 0), rs.RotMat(rs.Vec(0, 1, 0), rs.Vec(-1, 0, 0), rs.Vec(0, 0, 1))
    car.set_state(s)
    rows, pressed, counters, before = [], np.zeros(ROWS, bool), np.zeros(3), np.zeros(3, bool)
    for tick in range(8 * ROWS):
        s = car.get_state()
        now = np.array([s.is_jumping, s.is_flipping, s.has_double_jumped])
        counters += now != before  # odd while it lasts
        before = now
        if tick % 8 == 0:
            m = s.rot_mat
            rows.append(np.r_[s.pos.as_tuple(), np.array(s.vel.as_tuple()) * 10, np.array(s.ang_vel.as_tuple()) * 1000, m.forward.as_tuple(),
                              m.right.as_tuple(), m.up.as_tuple(), 0, counters, np.zeros(4)])
        c = rs.CarControls()
        c.throttle = .3
        for a, b, stick in presses:
            if a <= tick < b:
                c.jump, c.pitch = True, stick
                pressed[tick // 8] = True
        car.set_controls(c)
        arena.step(1)
    return np.array(rows), pressed


class TestOnTime(unittest.TestCase):
    def test_presses_move_to_the_row_before_the_body(self):
        L.init_sim()
        cars, pressed = zip(*(drive(presses) for presses, _ in GAMES.values()))
        n, first, pressed = ROWS * len(GAMES), np.repeat(np.arange(len(GAMES)) * ROWS, ROWS), np.concatenate(pressed)
        for late in range(5):
            bodies = np.concatenate([np.r_[np.repeat(car[:1], late, 0), car[:ROWS - late]] for car in cars])
            bodies[:, 19:22] = np.concatenate(cars)[:, 19:22]
            counters, back, force = on_time(bodies, np.ones(n, bool), np.arange(n) == first, first, pressed)
            new = np.where(force >= 0, force == 1, pressed[np.arange(n) - back])
            for k, (name, (_, wanted)) in enumerate(GAMES.items()):
                with self.subTest(late=late, game=name):
                    rows = slice(k * ROWS, (k + 1) * ROWS)
                    here = np.flatnonzero(new[rows])
                    self.assertEqual(here.tolist(), [r + late for r in wanted])
                    if not wanted:
                        self.assertFalse(counters[rows].any() or back[rows].any() or (force[rows] >= 0).any())
                        continue
                    lasts = counters[rows] & 1 == 1
                    begins = np.flatnonzero((lasts[1:] & ~lasts[:-1]).any(1)) + 1
                    self.assertEqual(begins.tolist(), [r + 1 for r in here if r - 1 not in here])  # every press begins something in the next row
                    held = np.flatnonzero(lasts[:, 0])
                    self.assertTrue(set(held - 1) <= set(here))  # and the car jumps only as long as the button is down


if __name__ == "__main__":
    unittest.main()
