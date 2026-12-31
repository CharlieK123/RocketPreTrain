"""python test_sight.py"""
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
from bc_loader import PAD_XY, load_action_table
from main import Model
from model.light import Light, network_of
from model.mirror import Mirror
from model.quick import Quick
from model.sight import FAR, FAST, FIELD, FINE, SIZE, Sight, closer, roll_on, sights

SIZES = 26, 22, 9, 7, 170


def rows(n=400, seed=0):
    """Rows whose places and speeds are possible. Both cars point anywhere."""
    draw = torch.Generator().manual_seed(seed)

    def turned():
        nose, other = (torch.nn.functional.normalize(torch.randn(n, 3, generator=draw), dim=1) for _ in range(2))
        roof = torch.nn.functional.normalize(other - (other * nose).sum(1, keepdim=True) * nose, dim=1)
        return torch.stack([nose, torch.linalg.cross(roof, nose), roof], 1)

    def place():
        return (torch.rand(n, 3, generator=draw) * 2 - 1) * torch.tensor([3800., 4900., 850.]) + torch.tensor([0., 0., 1000.])

    axes, its_axes, me, other, ball = turned(), turned(), place(), place(), place()
    speeds = [torch.randn(n, 3, generator=draw) * 700 for _ in range(3)]
    x = torch.zeros(n, 234)

    def seen(v):
        return torch.einsum("nij,nj->ni", axes, v)

    x[:, :3], x[:, 3:6], x[:, 9:12], x[:, 12:15] = me / torch.tensor(FIELD), seen(speeds[0]) / FAST, axes[:, 0], axes[:, 2]
    x[:, 26:29], x[:, 29:32] = seen(other - me) / FAR, seen(speeds[1] - speeds[0]) / FAST
    x[:, 35:38], x[:, 38:41] = seen(its_axes[:, 0]), seen(its_axes[:, 2])
    x[:, 48:51], x[:, 51:54] = seen(ball - me) / FAR, seen(speeds[2] - speeds[0]) / FAST
    x[:, 16] = (torch.arange(n) % 2).float()
    return x, ball, speeds[2]


class Ball(unittest.TestCase):
    def go(self, place, speed, *times):
        return roll_on(torch.tensor([place], dtype=torch.float32), torch.tensor([speed], dtype=torch.float32), times)[0]

    def test_falls_and_bounces(self):
        high = self.go((0, 0, 1000), (0, 0, 0), 1.)[0]
        self.assertAlmostEqual(float(high[2]), 1000 - 325, delta=20)
        heights = roll_on(torch.tensor([[0., 0., 1000.]]), torch.zeros(1, 3), [k / 30 for k in range(1, 121)])[0, :, 2]
        self.assertGreaterEqual(float(heights.min()), 93)
        again = float(heights[55:].max())  # it gets back up to a bit more than a third of the height
        self.assertTrue(330 < again < 480, again)

    def test_rolls_and_meets_walls(self):
        rolled = self.go((0, 0, 93), (1000, 0, 0), 1., 4.)
        self.assertAlmostEqual(float(rolled[0, 0]), 985, delta=15)
        self.assertAlmostEqual(float(rolled[1, 2]), 93, delta=1)
        side = self.go((3900, 1000, 93), (1000, 0, 0), 1.)[0]
        self.assertLess(float(side[0]), 3600)
        corner = self.go((3000, 4000, 93), (1000, 1000, 0), 1.)[0]
        self.assertTrue(7200 < float(corner[:2].sum()) < 7600, corner)  # to the wall at 7,930, and back with .6 of the speed
        self.assertGreater(float(self.go((0, 4900, 93), (0, 1500, 0), .5)[0, 1]), 5400)  # into the goal

    def test_left_and_right(self):
        _, place, speed = rows()
        swap = torch.tensor([-1., 1., 1.])
        torch.testing.assert_close(roll_on(place * swap, speed * swap), roll_on(place, speed) * swap)


class Sights(unittest.TestCase):
    def test_numbers(self):
        x, ball, speed = rows()
        s = sights(x)
        self.assertEqual(tuple(s.shape), (len(x), SIZE))
        self.assertTrue(bool(s.isfinite().all()))
        torch.testing.assert_close(s[:, 88:91] * torch.tensor(FIELD), ball, atol=.5, rtol=0)  # where the ball is
        torch.testing.assert_close(s[:, 91:94] * FAST, speed, atol=.5, rtol=0)

    def test_other_car_gone(self):
        x, _, _ = rows()
        x[:, 26:48] = 0
        x[:, 46] = 1
        a = sights(x)
        x[:, 26:32] = .3  # whatever is left in its places doesn't show
        torch.testing.assert_close(a, sights(x))

    def test_mirror(self):
        x, _, _ = rows()
        ids, odds = torch.zeros(len(x), 1, dtype=torch.long), torch.ones(len(x), 1)
        torch.manual_seed(0)
        there = Mirror(load_action_table(), PAD_XY, torch.device("cpu"))(tuple(x.split(SIZES, 1)), ids, odds)[0]
        torch.testing.assert_close(sights(torch.cat(there, 1)).abs(), sights(x).abs(), atol=2e-3, rtol=0)


class Closer(unittest.TestCase):
    def test_numbers(self):
        x, _, _ = rows()
        own, other, ball = closer(x).split(FINE, 1)
        self.assertTrue(bool(closer(x).isfinite().all()))
        torch.testing.assert_close(ball[:, :3], torch.tanh(4 * x[:, 48:51]))
        torch.testing.assert_close(own[:, 30 + 9:30 + 15], torch.tanh(64 * x[:, 20:26]))  # both goals, 64 times
        near = x.clone()
        near[:, 48:51] = torch.tensor([100., 20., 0.]) / FAR
        moved = near.clone()
        moved[:, 49] += 5 / FAR  # five units to the side are a thousandth in the row
        self.assertGreater(float((closer(moved) - closer(near)).abs().max(1).values.min()), .05)
        x[:, 26:48] = 0  # the other car is gone
        self.assertTrue(bool(closer(x).isfinite().all()))

    def test_mirror(self):
        x, _, _ = rows()
        ids, odds = torch.zeros(len(x), 1, dtype=torch.long), torch.ones(len(x), 1)
        torch.manual_seed(0)
        there = Mirror(load_action_table(), PAD_XY, torch.device("cpu"))(tuple(x.split(SIZES, 1)), ids, odds)[0]
        torch.testing.assert_close(closer(torch.cat(there, 1)).abs(), closer(x).abs(), atol=2e-3, rtol=0)


class Network(unittest.TestCase):
    def test_learns_and_loads(self):
        x, _, _ = rows()
        for fine, width in (False, 256), (True, 256), (True, 128):
            net = Model(sight=True, fine=fine, width=width).scale_to(x)
            seen = net.encoder.sight(x)
            self.assertEqual(seen.shape[1], 234 + SIZE + fine * sum(FINE))
            self.assertLess(float(seen.mean(0).abs().max()), 1e-3)
            net(*x.split(SIZES, 1)).logsumexp(1).sum().backward()
            self.assertTrue(all(w.grad is not None for w in net.parameters()))
            again = network_of(net.state_dict())
            again.load_state_dict(net.state_dict())
            with torch.no_grad():
                torch.testing.assert_close(again(*x[:9].split(SIZES, 1)), net(*x[:9].split(SIZES, 1)))

    def test_older_bots_stay(self):
        self.assertFalse(any("sight" in name for name in Model().state_dict()))
        self.assertEqual(sum(w.numel() for w in Model().parameters()), 7049755)
        self.assertIsNone(network_of(Model().state_dict()).encoder.sight)

    def test_quick(self):
        x, _, _ = rows()
        light, quick = Light(64).scale_to(x), Quick(64, 90).scale_to(x)
        torch.testing.assert_close(quick.features(x), Sight(fine=True).seen(x))  # as much as main.Model
        self.assertEqual(sum(w.numel() for w in Quick().parameters()), 917783)
        for net in light, quick:
            net(*x.split(SIZES, 1)).logsumexp(1).sum().backward()
            self.assertTrue(all(w.grad is not None for w in net.parameters()))
            again = network_of(net.state_dict())
            self.assertIs(type(again), type(net))
            again.load_state_dict(net.state_dict())
            with torch.no_grad():
                torch.testing.assert_close(again(*x[:9].split(SIZES, 1)), net(*x[:9].split(SIZES, 1)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
