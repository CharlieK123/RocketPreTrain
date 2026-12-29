"""model/entity.py. python test_entity.py"""
import contextlib
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from model.entity import EntityModel, look_at
from model.light import network_of
from model.muon import Muon
from model.sight import FAR, TIMES, roll_on
from test_faster import Copies
from test_sight import SIZES, rows


class TestEntity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = rows(64)[0]
        self.x[:, 64:] = torch.rand(64, 170) - .5  # those rows leave the pads out

    def test_saved(self):
        """Saved weights say which network they belong to. Muon turns all of its matrices, and none is left out of the learning."""
        for width, blocks in (128, 1), (128, 3), (256, 2):
            net = EntityModel(width=width, blocks=blocks).scale_to(self.x)
            again = network_of(net.state_dict())
            again.load_state_dict(net.state_dict())
            torch.testing.assert_close(again(*self.x.split(SIZES, 1)), net(*self.x.split(SIZES, 1)))
            learner, last = Muon(net.parameters(), lr=1e-3), []
            for _ in range(3):  # what comes from the pads starts at nothing, so the way to them learns from the second step on
                last = [w.detach().clone() for w in net.parameters()]
                learner.zero_grad()
                torch.nn.functional.cross_entropy(net(*self.x.split(SIZES, 1)), torch.arange(64)).backward()
                learner.step()
            unused = [name for (name, w), old in zip(net.named_parameters(), last) if torch.equal(w, old)]
            self.assertEqual(unused, [])

    def test_pads(self):
        """The own car sees each pad by itself, wherever it stands in the list."""
        net = EntityModel(width=128, blocks=1).scale_to(self.x)
        torch.nn.init.normal_(net.blocks[0].from_pads.weight)
        pads = torch.rand(64, 34, 5) - .5
        shuffled = pads[:, torch.randperm(34)]
        torch.testing.assert_close(look_at(shuffled.flatten(1)).sum(1), look_at(pads.flatten(1)).sum(1))
        block, w, path = net.blocks[0], torch.randn(5, 64, 128), torch.randn(5, 64, 128)

        def out(some):
            seen = net.pads(look_at(some.flatten(1))).view(64, 34, 2, -1).transpose(1, 2).split((16, 32), -1)
            return block(w, path, seen)

        torch.testing.assert_close(out(shuffled), out(pads), atol=1e-4, rtol=1e-4)
        self.assertGreater((out(pads + .1) - out(pads)).abs().max(), .1)

    def test_path(self):
        """The five tokens of the path are the five times, in their order."""
        net, taken = EntityModel(width=64, blocks=1), []
        net.path_up.register_forward_hook(lambda layer, given, _: taken.append(given[0]))
        x = rows(8)[0]
        net(*x.split(SIZES, 1))  # not scaled, so the numbers are as model/sight.py works them out
        self.assertEqual(taken[0].shape, (5, 8, 17))
        nose, roof = x[:, 9:12], x[:, 12:15]
        axes = torch.stack([nose, torch.linalg.cross(roof, nose), roof], 1)
        field = torch.tensor([4096., 6000., 2044.])
        me, speed = x[:, :3] * field, torch.einsum("nij,ni->nj", axes, x[:, 3:6]) * 2300
        ball = me + torch.einsum("nij,ni->nj", axes, x[:, 48:51]) * FAR
        path = roll_on(ball, speed + torch.einsum("nij,ni->nj", axes, x[:, 51:54]) * 2300)
        for k in range(len(TIMES)):
            torch.testing.assert_close(taken[0][k, :, 12:15], torch.einsum("nij,nj->ni", axes, path[:, k] - me) / FAR, atol=1e-4, rtol=1e-3)

    def test_nothing_from_the_processor(self):
        """A recorded CUDA graph can hold a whole pass, as with main.Model (test_faster.py)."""
        with mock.patch("torch.autocast", lambda *_, **__: contextlib.nullcontext()):
            objects, net = [torch.zeros(4, n, device="meta") for n in SIZES], EntityModel(blocks=2).to("meta")
            net(*objects)
            fresh = AssertionError("A pass makes a tensor of numbers from the processor")
            with Copies() as copies, mock.patch("torch.tensor", side_effect=fresh), mock.patch("torch.Tensor.new_tensor", side_effect=fresh):
                self.assertEqual(net(*objects).shape, (4, 279))
            self.assertFalse(copies.seen)


if __name__ == "__main__":
    unittest.main(verbosity=2)
