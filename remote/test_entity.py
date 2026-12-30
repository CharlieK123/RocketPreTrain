"""model/entity.py. python test_entity.py"""
import contextlib
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import faster
from ffn_test import DECODERS, FITTED
from model.entity import Block, EntityModel, heads_of, network
from model.light import network_of
from model.muon import Muon
from model.sight import FAR, FINE, TIMES, roll_on
from test_faster import Copies
from test_sight import SIZES, rows


class TestEntity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = rows(64)[0]
        self.x[:, 64:] = torch.rand(64, 170) - .5  # those rows leave the pads out

    def test_saved(self):
        """Saved weights say which network they belong to. Muon turns all of its matrices, and none is left out of the learning."""
        for width, kind in ((128, {"blocks": 1}), (128, {"blocks": 3}), (256, {"blocks": 2}), (64, {"blocks": (), "decoder": 1, "path_tokens": True}), (64, {"blocks": (5,), "decoder": 2, "action": True, "thinkers": 3}),
                            *((128, {("blocks" if name == "fitted" else name): value for name, value in kind.items()}) for kind in DECODERS.values())):
            net = EntityModel(width=width, **kind).scale_to(self.x)
            again = network_of(net.state_dict())
            again.load_state_dict(net.state_dict())
            self.assertEqual((len(again.blocks), len(again.decoder), again.action), (len(net.blocks), len(net.decoder), net.action))
            torch.testing.assert_close(again(*self.x.split(SIZES, 1)), net(*self.x.split(SIZES, 1)))
            learner, last = Muon(net.parameters(), lr=1e-3), []
            for _ in range(2):
                last = [w.detach().clone() for w in net.parameters()]
                learner.zero_grad()
                torch.nn.functional.cross_entropy(net(*self.x.split(SIZES, 1)), torch.arange(64)).backward()
                learner.step()
            unused = [name for (name, w), old in zip(net.named_parameters(), last) if torch.equal(w, old)]
            self.assertEqual(unused, [], kind)

    def test_five_tokens(self):
        """Nothing is read but own car, game, other car, ball and pads, and in no network that a job here can start are pads tokens of their own."""
        for kind in {"blocks": 4}, {"blocks": (5,), "decoder": 3}:
            net, read = EntityModel(width=64, **kind), []
            for layer in [part.key for part in net.modules() if hasattr(part, "key")]:
                layer.register_forward_hook(lambda _, given, out: read.append(len(out)))
            net(*self.x.split(SIZES, 1))
            self.assertEqual(set(read), {5})
        for name, kind in {**DECODERS, **FITTED, **faster.FITTED}.items():
            tokens = max(len(part.key.each) for part in network(**kind).modules() if hasattr(part, "key"))
            self.assertEqual(tokens, 10 if name == "path as tokens" else 5, name)

    def test_more_on_pads(self):
        """Their token gets 15 numbers for each pad, the first five as they are in the row."""
        net, taken = EntityModel(width=64, blocks=1, more_on_pads=True), []
        net.encoders[4].register_forward_pre_hook(lambda _, given: taken.append(given[0]))
        net(*self.x.split(SIZES, 1))
        pads = taken[0].view(64, 34, 15)
        torch.testing.assert_close(pads[..., :5].flatten(1), self.x[:, 64:])
        torch.testing.assert_close(pads[..., 11:14].norm(dim=-1), torch.ones(64, 34))
        torch.testing.assert_close(pads[..., 14], (pads[..., 2:5].norm(dim=-1) + .01).log())

    def test_path(self):
        """The ball's token gets the places of the ball at five times, seen from the own car. As tokens they are the five times, in their order."""
        x = rows(8)[0]
        nose, roof = x[:, 9:12], x[:, 12:15]
        axes = torch.stack([nose, torch.linalg.cross(roof, nose), roof], 1)
        field = torch.tensor([4096., 6000., 2044.])
        me, speed = x[:, :3] * field, torch.einsum("nij,ni->nj", axes, x[:, 3:6]) * 2300
        ball = me + torch.einsum("nij,ni->nj", axes, x[:, 48:51]) * FAR
        path = roll_on(ball, speed + torch.einsum("nij,ni->nj", axes, x[:, 51:54]) * 2300)
        wanted = torch.stack([torch.einsum("nij,nj->ni", axes, path[:, k] - me) / FAR for k in range(len(TIMES))])
        for tokens in False, True:
            net, taken = EntityModel(width=64, blocks=1, path_tokens=tokens), []
            (net.path_up if tokens else net.encoders[3]).register_forward_hook(lambda layer, given, _: taken.append(given[0]))
            net(*x.split(SIZES, 1))  # not scaled, so the numbers are as model/sight.py works them out
            if tokens:
                self.assertEqual(taken[0].shape, (5, 8, 17))
                found = taken[0][..., 12:15]
            else:
                self.assertEqual(taken[0].shape, (8, 9 + FINE[2] + 85))
                found = taken[0][:, -85:-10].view(8, 5, 5, 3)[:, 4].transpose(0, 1)
            torch.testing.assert_close(found, wanted, atol=1e-4, rtol=1e-3)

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
        whole, part = Block(128, 2, 512, 1, 10), Block(128, 2, 512, 1, 0)
        part.load_state_dict({name: w for name, w in whole.state_dict().items() if name.split(".")[0] not in ("key", "value")})
        x, path = torch.randn(5, 7, 128), torch.randn(5, 7, 128)
        z = whole.norm1(torch.cat((x, path)))
        torch.testing.assert_close(part(x[:1], known=[heads_of(layer(z), 2) for layer in (whole.key, whole.value)]), whole(x, path))

    def test_action(self):
        """The learned token starts the same for every row. The own car's token is then only one of those that are read."""
        net, taken = EntityModel(width=64, blocks=(5,), decoder=1, action=True), []
        net.decoder[0].register_forward_pre_hook(lambda _, given: taken.append(given[0]))
        net(*self.x.split(SIZES, 1))
        torch.testing.assert_close(taken[0], net.learned.expand(-1, 64, -1))
        with self.assertRaises(ValueError):
            EntityModel(blocks=(5, 2))

    def test_some(self):
        """In a block for two, own car and game are worked on, and the others stay as they are."""
        net, seen = EntityModel(width=64, blocks=(5, 2, 1)), []
        for block in net.blocks[1:]:
            block.register_forward_pre_hook(lambda _, given: seen.append(given[0]))
        net(*self.x.split(SIZES, 1))
        self.assertEqual([torch.equal(a, b) for a, b in zip(*seen)], [False, False, True, True, True])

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
