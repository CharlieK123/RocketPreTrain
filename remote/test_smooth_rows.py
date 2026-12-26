"""smooth_rows.py against cars and a ball whose true places are known."""
import unittest

import numpy as np

from smooth_rows import KICK, LEAD, smooth_rows


def drive(n=400, seed=0):
    """A car with the ball on its roof, in turns: true rows [n, 70], as they come out of a replay, and the seconds between."""
    rng = np.random.default_rng(seed)
    dt = rng.choice([4, 6, 8, 10, 12], n) / 120
    t = dt.cumsum()

    def at(t):
        out = np.zeros((len(t), 70))
        out[:, :3] = np.stack([2000 * np.sin(t / 2), 2000 * np.cos(t / 2), np.full(len(t), 150)], 1)
        out[:, 3:5] = 10 * np.stack([1000 * np.cos(t / 2), -1000 * np.sin(t / 2)], 1)
        out[:, 10:19] = out[:, 36:45] = out[:, :9]
        out[:, 12] = 17
        out[:, [36, 37]] *= -1
        out[:, [39, 40]] *= -1
        return out

    car, ball = rng.integers(1, 13, n) / 120, rng.integers(1, 8, n) / 120
    stored = at(t - car)
    stored[:, :9] = at(t - ball)[:, :9]
    return at(t), at(t - car.mean()), stored.astype(np.float32), dt


class TestSmoothRows(unittest.TestCase):
    def test_nearer_to_the_truth(self):
        """The ball lies still over the car, and both cars are where they were at their mean age."""
        now, then, stored, dt = drive()
        reset = np.arange(len(stored)) == 0
        out, middle = smooth_rows(stored, dt, reset), slice(10, -10)
        jumps = [np.linalg.norm((a[:, :2] - a[:, 10:12])[middle], axis=1) for a in (stored, out)]
        self.assertGreater(jumps[0].mean(), 25)
        self.assertLess(jumps[1].mean(), 12)
        for k in 10, 36:
            wrong = [np.linalg.norm((a - then)[middle, k:k + 3], axis=1).mean() for a in (stored, out)]
            self.assertGreater(wrong[0], 20)
            self.assertLess(wrong[1], 10)
        rest = np.r_[3:10, 13:36, 39:70]
        self.assertTrue((out[:, rest] == stored[:, rest]).all())  # only places change
        self.assertAlmostEqual(LEAD, 6.5 - 4, delta=.1)

    def test_what_does_not_belong_together(self):
        """Nothing is carried over a hit, a new game or a car that wasn't there, and nothing moves far."""
        _, _, stored, dt = drive()
        reset = np.arange(len(stored)) == 0
        reset[200] = True
        other = stored.copy()
        other[200:, [0, 1, 10, 11, 36, 37]] += 3000  # another game
        a, b = smooth_rows(stored, dt, reset), smooth_rows(other, dt, reset)
        np.testing.assert_array_equal(a[:200], b[:200])
        np.testing.assert_allclose(a[200:, 10] + 3000, b[200:, 10], atol=.01)

        hit = stored.copy()
        hit[100:, 3] += 20 * KICK  # the ball only
        c = smooth_rows(hit, dt, reset)
        short = smooth_rows(hit[:100], dt[:100], reset[:100])
        np.testing.assert_allclose(c[:100, :3], short[:, :3], atol=.01)

        gone = stored.copy()
        gone[50:60, 10:36] = 0
        gone[70:80, 36 + 24] = 1
        d = smooth_rows(gone, dt, reset)
        self.assertTrue((d[50:60, 10:36] == 0).all())
        np.testing.assert_array_equal(d[70:80, 36:39], gone[70:80, 36:39])
        self.assertLess(np.abs(d[:, 10:13] - gone[:, 10:13]).max(), 150)


if __name__ == "__main__":
    unittest.main()
