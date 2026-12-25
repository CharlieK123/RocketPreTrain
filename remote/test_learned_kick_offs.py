"""The learned kick-offs have to hold the right moves, and each row the state in which its move was made."""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import learned_kick_offs as K  # noqa: E402
from bc_loader import load_action_table  # noqa: E402

HIT, FLOOR, FLIPPING, BALL = 59, 16, 19, slice(48, 51)


class LearnedKickOffs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = K.rows(6000, seed=3)

    def test_forty_run_ups_for_each_spot(self):
        spot, moves = K.load()
        self.assertEqual(np.bincount(spot).tolist(), [40] * 5)
        self.assertEqual(moves.shape, (200, 45))
        self.assertTrue(((moves >= 0) & (moves < 279)).all())

    def test_every_run_up_starts_at_its_spot_and_ends_at_the_ball(self):
        d, (spot, _) = self.rows, K.load()
        starts = d["inputs"][d["start"], :2] * [4096, 6000]
        self.assertLess(np.abs(starts - K.SPOTS[spot[d["run_up"][d["start"]]]]).max(), 2)
        self.assertTrue((d["left"][np.r_[d["start"][1:], True]] == 1).all())
        winner = (d["left"] == 1) & d["first"]
        self.assertLess(np.linalg.norm(d["inputs"][winner, BALL], axis=1).max() * 5120, 450)
        self.assertTrue((d["inputs"][:, HIT] == 0).all())

    def test_the_moves_are_those_of_the_run_up(self):
        d, (_, moves) = self.rows, K.load()
        at = np.flatnonzero(d["start"])
        for a, b in zip(at[:50], at[1:51]):
            np.testing.assert_array_equal(d["move"][a:b], moves[d["run_up"][a], :b - a])

    def test_a_flip_comes_with_its_press(self):
        """In shards the body flips rows before or after its label. Here it must be the row before, and nearly always there."""
        d, table = self.rows, load_action_table()
        flips = d["inputs"][:, FLIPPING] > .5
        new = np.flatnonzero(flips[1:] & ~flips[:-1] & ~d["start"][1:])
        pressed = (table[d["move"][new], 5] > .5) & (np.abs(table[d["move"][new], 2:5]).max(1) > .45)
        self.assertTrue(pressed.all())
        flipped = np.maximum.reduceat(flips, np.flatnonzero(d["start"]))
        self.assertGreater(flipped.mean(), .9)

    def test_same_seed_same_rows(self):
        a, b = K.rows(300, seed=5), K.rows(300, seed=5)
        for q in a:
            np.testing.assert_array_equal(a[q], b[q])


if __name__ == "__main__":
    unittest.main()
