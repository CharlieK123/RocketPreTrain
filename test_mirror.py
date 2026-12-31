"""A play seen in the mirror gives the inputs and the move that model/mirror.py makes of the original's."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

import bc_loader as L
from model.mirror import SIZES, Mirror
from model.observation import ObservationBuilder

sys.path.insert(0, str(Path(__file__).parent / "remote"))


def observations(rows, mechanics, view):
    batch = L.make_batch(rows, mechanics, None, np.arange(len(rows)), view, None)
    return np.concatenate(ObservationBuilder().from_bc(batch), axis=-1)


class TestMirror(unittest.TestCase):
    def test_against_mirrored_replay(self):
        from test_retrain import drive

        L.init_sim()
        rng, table = np.random.default_rng(0), L.load_action_table()
        rows = drive(0)[::7]
        n = len(rows)
        view, mechanics = rng.integers(0, 2, n), np.zeros((n, 60), np.float16)
        mechanics[:, 26:] = rng.random((n, 34))  # how far each pad has recharged
        across = np.linalg.norm(L.PAD_XY[:, None] * [-1, 1] - L.PAD_XY[None], axis=-1).argmin(1)

        other, others = rows.copy(), mechanics.copy()
        others[:, 26:] = mechanics[:, 26 + across]
        for o in (0, 10, 36):  # ball and cars: place and speed mirror, spin mirrors the other way round
            other[:, [o, o + 3, o + 7, o + 8]] *= -1
            if o:  # nose and roof mirror, and the right side becomes the left one
                other[:, [o + 9, o + 13, o + 14, o + 15]] *= -1
        real = observations(other, others, view)

        mirror = Mirror(table, L.PAD_XY)
        x = torch.from_numpy(observations(rows, mechanics, view))
        self.assertLess(np.abs(torch.cat(mirror.image(x.split(SIZES, -1)), -1).numpy() - real).max(), 2e-3)

        ids = torch.from_numpy(rng.integers(0, 279, (n, 16)))
        probs = torch.from_numpy(rng.dirichlet(np.ones(16) / 4, n)).float()
        objects, moves, odds = mirror(x.split(SIZES, -1), ids, probs, generator=torch.Generator().manual_seed(0))
        seen = torch.cat(objects, -1)
        turned = (seen != x).any(-1)
        self.assertTrue(.35 < turned.float().mean() < .5)
        self.assertTrue(torch.equal(moves[~turned], ids[~turned]) and torch.equal(odds[~turned], probs[~turned]))
        self.assertTrue(torch.allclose(odds.sum(-1), torch.ones(n)))
        gap = np.abs(table[ids[turned]] * [1, -1, 1, -1, -1, 1, 1, 1] - table[moves[turned]]).sum(-1)
        self.assertLessEqual(gap[odds[turned].numpy() > 0].max(), .65)


if __name__ == "__main__":
    unittest.main()
