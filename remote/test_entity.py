"""model/entity.py. python test_entity.py"""
import contextlib
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from ffn_test import DECODERS
from model.entity import Block, EntityModel, heads_of, look_at, network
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
        for width, kind in ((128, {"blocks": 1}), (128, {"blocks": 3}), (256, {"blocks": 2}), (64, {"blocks": (), "decoder": 1}), (64, {"blocks": (5,), "decoder": 2, "action": True, "thinkers": 3}),
                            *((128, {("blocks" if name == "fitted" else name): value for name, value in kind.items()}) for kind in DECODERS.values())):
            net = EntityModel(width=width, **kind).scale_to(self.x)
            again = network_of(net.state_dict())
            again.load_state_dict(net.state_dict())
            self.assertEqual((len(again.blocks), len(again.decoder), again.action), (len(net.blocks), len(net.decoder), net.action))
            torch.testing.assert_close(again(*self.x.split(SIZES, 1)), net(*self.x.split(SIZES, 1)))
            learner, last = Muon(net.parameters(), lr=1e-3), []
            for _ in range(3):  # what comes from the pads starts at nothing, so the way to them learns from the second step on
                last = [w.detach().clone() for w in net.parameters()]
                learner.zero_grad()
                torch.nn.functional.cross_entropy(net(*self.x.split(SIZES, 1)), torch.arange(64)).backward()
                learner.step()
            unused = [name for (name, w), old in zip(net.named_parameters(), last) if torch.equal(w, old)]
            self.assertEqual(unused, [], kind)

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
            return block(w, seen, path)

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

    def test_decoder(self):
        """It works on nothing but the token that asks. What that reads is worked out once, and is what a block of its own would read."""
        for kind in {"decoder": 3}, {"decoder": 3, "action": True}, {"decoder": 3, "thinkers": 4}:
            net, calls = EntityModel(width=128, blocks=(5,), **kind).scale_to(self.x), []
            net.key.register_forward_hook(lambda *_: calls.append(1))
            shapes = []
            for block in net.decoder:
                block.register_forward_hook(lambda _, given, out: shapes.append((len(given[0]), len(out))))
            net(*self.x.split(SIZES, 1))
            n = kind.get("thinkers", 1)
            self.assertEqual((len(calls), shapes), (1, [(n, n), (n, n), (n, 1)]))
        torch.manual_seed(1)
        whole, part = Block(128, 2, 512, 1), Block(128, 2, 512, 1, tells=0)
        part.load_state_dict({name: w for name, w in whole.state_dict().items() if name.split(".")[0] not in ("key", "value")})
        x, path, pads = torch.randn(5, 7, 128), torch.randn(5, 7, 128), (torch.randn(7, 2, 34, 16), torch.randn(7, 2, 34, 32))
        z = whole.norm1(torch.cat((x, path)))
        torch.testing.assert_close(part(x[:1], pads, known=[heads_of(layer(z), 2) for layer in (whole.key, whole.value)]), whole(x, pads, path))

    def test_action(self):
        """The learned token starts the same for every row. The own car's token is then only one of those that are read."""
        net, taken = EntityModel(width=64, blocks=(5,), decoder=1, action=True), []
        net.decoder[0].register_forward_pre_hook(lambda _, given: taken.append(given[0]))
        net(*self.x.split(SIZES, 1))
        torch.testing.assert_close(taken[0], net.learned.expand(-1, 64, -1))
        with self.assertRaises(ValueError):
            EntityModel(blocks=(5, 2))

    def test_some(self):
        """In a block for two, own car and game are worked on, and the others stay as they are. Those after them can have narrow networks."""
        net, seen = EntityModel(width=64, blocks=(5, 2, 1)), []
        net.blocks[1].register_forward_pre_hook(lambda _, given: seen.append(given[0]))
        net.blocks[2].register_forward_pre_hook(lambda _, given: seen.append(given[0]))
        net(*self.x.split(SIZES, 1))
        before, after = seen
        self.assertEqual([torch.equal(a, b) for a, b in zip(before, after)], [False, False, True, True, True])
        thin = EntityModel(width=64, blocks=2, slim=4).blocks[0]
        self.assertEqual([len(one.weight) for one in (*thin.up.each, *thin.thin_up.each)], [256, 256, 64, 64, 64])
        x, path, pads = torch.randn(5, 7, 64), torch.randn(5, 7, 64), (torch.randn(7, 1, 34, 16), torch.randn(7, 1, 34, 32))
        for layer in (thin.out, thin.from_pads):  # so that only the feed-forward networks add something
            for weight in layer.parameters():
                torch.nn.init.zeros_(weight)
        z, gelu = thin.norm2(x), torch.nn.functional.gelu
        alone = [x[i] + down(gelu(up(z[i]))) for i, (up, down) in enumerate(zip((*thin.up.each, *thin.thin_up.each), (*thin.down.each, *thin.thin_down.each)))]
        torch.testing.assert_close(thin(x, pads, path), torch.stack(alone))

    def test_nothing_from_the_processor(self):
        """A recorded CUDA graph can hold a whole pass, as with main.Model (test_faster.py)."""
        with mock.patch("torch.autocast", lambda *_, **__: contextlib.nullcontext()):
            for kind in DECODERS.values():
                objects, net = [torch.zeros(4, n, device="meta") for n in SIZES], network(**kind).to("meta")
                net(*objects)
                fresh = AssertionError("A pass makes a tensor of numbers from the processor")
                with Copies() as copies, mock.patch("torch.tensor", side_effect=fresh), mock.patch("torch.Tensor.new_tensor", side_effect=fresh):
                    self.assertEqual(net(*objects).shape, (4, 279))
                self.assertFalse(copies.seen, kind)


if __name__ == "__main__":
    unittest.main(verbosity=2)
