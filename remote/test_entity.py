"""model/entity.py. python test_entity.py"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import faster
from bc_loader import PAD_XY, load_action_table
from every_play import following
from ffn_test import DECODERS, DEEPER, FITTED
from loader import ObservationBatch
from model.entity import Block, EntityModel, heads_of, network
from model.light import network_of
from model.mirror import Mirror
from model.muon import Muon
from model.sight import FAR, FINE, TIMES, roll_on
from model.train import Optimise
from test_faster import Copies
from test_sight import SIZES, rows


class TestEntity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = rows(64)[0]
        self.x[:, 64:] = torch.rand(64, 170) - .5  # those rows leave the pads out

    def test_saved(self):
        """Saved weights say which network they belong to. Muon turns all of its matrices, and none is left out of the learning."""
        for width, kind in ((128, {"blocks": 1}), (128, {"blocks": 3}), (256, {"blocks": 2}), (64, {"blocks": (), "decoder": 1, "path": "tokens"}), (64, {"blocks": 2, "path": "ball"}), (64, {"blocks": (5,), "decoder": 2, "action": True, "thinkers": 3}),
                            (64, {"blocks": (5,), "decoder": 3, "moves": 4, "own_keys": True}),
                            *((128, {("blocks" if name == "fitted" else name): value for name, value in kind.items()}) for kind in DECODERS.values() if "fitted" in kind)):
            net = EntityModel(width=width, **kind).scale_to(self.x)
            again = network_of(net.state_dict())
            again.load_state_dict(net.state_dict())
            self.assertEqual((len(again.blocks), len(again.decoder), again.action, again.path, again.moves), (len(net.blocks), len(net.decoder), net.action, net.path, net.moves))
            torch.testing.assert_close(again(*self.x.split(SIZES, 1)), net(*self.x.split(SIZES, 1)))
            learner, last = Muon(net.parameters(), lr=1e-3), []
            for _ in range(2):
                last = [w.detach().clone() for w in net.parameters()]
                learner.zero_grad()
                many = {"said": torch.arange(64 * 3).view(64, 3)} if net.moves > 1 else {}
                torch.nn.functional.cross_entropy(net(*self.x.split(SIZES, 1), **many).view(-1, 279), torch.arange(64).repeat(net.moves)).backward()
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
            if "fitted" not in kind:
                continue
            tokens = max(len(part.key.each) for part in network(**kind).modules() if hasattr(part, "key"))
            self.assertEqual(tokens, 5, name)

    def test_same_inputs(self):
        """All networks that remote/ffn_test.py --decoders compares get the very same 820 numbers in the same five tokens, and know nothing but those."""
        first = None
        for name, kind in {**DECODERS, **DEEPER}.items():
            net, taken = network(**kind).scale_to(self.x), {}
            encoder = getattr(net, "encoder", None)
            five = [net.encoders[i] for i in (0, 2, 3, 1, 4)] if encoder is None else [encoder.self_encoder, encoder.opp_encoder, encoder.ball_encoder, encoder.env_encoder, encoder.boost_encoder]
            hooks = [layer.register_forward_pre_hook(lambda _, given, i=i: taken.update({i: given[0]})) for i, layer in enumerate(five)]
            net(*self.x.split(SIZES, 1))
            self.assertEqual([taken[i].shape[1] for i in range(5)], [157, 57, 39, 57, 510], name)
            first = first or taken
            self.assertTrue(all(torch.equal(first[i], taken[i]) for i in range(5)), name)
            for hook in hooks:
                hook.remove()
            for layer in five:
                layer.register_forward_hook(lambda _, given, out: torch.zeros_like(out))
            blind = net(*self.x.split(SIZES, 1))
            torch.testing.assert_close(blind, blind[:1].expand_as(blind), msg=name)

    def test_pads(self):
        """Their token gets 15 numbers for each pad, the first five as they are in the row."""
        net, taken = EntityModel(width=64, blocks=1), []
        net.encoders[4].register_forward_pre_hook(lambda _, given: taken.append(given[0]))
        net(*self.x.split(SIZES, 1))
        pads = taken[0].view(64, 34, 15)
        torch.testing.assert_close(pads[..., :5].flatten(1), self.x[:, 64:])
        torch.testing.assert_close(pads[..., 11:14].norm(dim=-1), torch.ones(64, 34))
        torch.testing.assert_close(pads[..., 14], (pads[..., 2:5].norm(dim=-1) + .01).log())

    def test_path(self):
        """Whoever gets them, among the numbers on the ball's path are its places at five times, seen from the own car. As tokens they are the five times, in order."""
        x = rows(8)[0]
        nose, roof = x[:, 9:12], x[:, 12:15]
        axes = torch.stack([nose, torch.linalg.cross(roof, nose), roof], 1)
        field = torch.tensor([4096., 6000., 2044.])
        me, speed = x[:, :3] * field, torch.einsum("nij,ni->nj", axes, x[:, 3:6]) * 2300
        ball = me + torch.einsum("nij,ni->nj", axes, x[:, 48:51]) * FAR
        path = roll_on(ball, speed + torch.einsum("nij,ni->nj", axes, x[:, 51:54]) * 2300)
        wanted = torch.stack([torch.einsum("nij,nj->ni", axes, path[:, k] - me) / FAR for k in range(len(TIMES))])
        for way in "cars", "ball", "tokens":
            net, taken = EntityModel(width=64, blocks=1, path=way), []
            for layer in (net.path_up,) if way == "tokens" else (net.encoders[0], net.encoders[2], net.encoders[3]):
                layer.register_forward_hook(lambda layer, given, _: taken.append(given[0]))
            net(*x.split(SIZES, 1))  # not scaled, so the numbers are as model/sight.py works them out
            if way == "tokens":
                self.assertEqual(taken[0].shape, (5, 8, 17))
                found = taken[0][..., 12:15]
            else:
                self.assertEqual([t.shape[1] for t in taken], [26 + FINE[0] + 80, 22 + FINE[1] + 5, 9 + FINE[2]] if way == "cars" else [26 + FINE[0], 22 + FINE[1], 9 + FINE[2] + 85])
                found = (taken[0][:, -80:-5] if way == "cars" else taken[2][:, -85:-10]).view(8, 5, 5, 3)[:, 4].transpose(0, 1)
            torch.testing.assert_close(found, wanted, atol=1e-4, rtol=1e-3)
            if way == "cars":
                here = x[:, 46] < .5
                torch.testing.assert_close(taken[1][:, -5:] * here[:, None], taken[1][:, -5:])
                self.assertFalse(torch.allclose(taken[0][:, -5:], taken[1][:, -5:]))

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

    def test_own_keys(self):
        """Each block of the decoder reads by keys and values of its own. If all are the same it's the network that shares one set."""
        shared = EntityModel(width=64, blocks=(5,), decoder=3, moves=4).scale_to(self.x)
        own = EntityModel(width=64, blocks=(5,), decoder=3, moves=4, own_keys=True)
        weights, same = own.state_dict(), shared.state_dict()
        own.load_state_dict({name: same[name if name in same else {"keys": "key", "values": "value"}[name.split(".")[0]] + name[name.index(".each"):]] for name in weights})
        said = torch.arange(64 * 3).view(64, 3)
        for more in {}, {"said": said}:
            torch.testing.assert_close(own(*self.x.split(SIZES, 1), **more), shared(*self.x.split(SIZES, 1), **more))
        for i in range(3):
            before = own(*self.x.split(SIZES, 1))
            torch.nn.init.normal_((own.values[i - 1] if i else own.value).each[2].weight, std=.1)
            self.assertFalse(torch.allclose(own(*self.x.split(SIZES, 1)), before))

    def test_moves(self):
        """The first of several moves is the one that it plays without the others, and each only knows the moves before it."""
        net, said = EntityModel(width=128, blocks=(5,), decoder=2, moves=4).scale_to(self.x), torch.arange(64 * 3).view(64, 3)
        torch.nn.init.normal_(net.policy.fc2.weight)
        with torch.no_grad():
            all_four = net(*self.x.split(SIZES, 1), said=said)
            self.assertEqual(all_four.shape, (4, 64, 279))
            torch.testing.assert_close(all_four[0], net(*self.x.split(SIZES, 1)), atol=1e-4, rtol=1e-3)
            for n in range(3):
                torch.testing.assert_close(net(*self.x.split(SIZES, 1), said=said[:, :n]), all_four[:n + 1], atol=1e-4, rtol=1e-3)
                other = said.clone()
                other[:, n] = 278 - other[:, n]
                changed = (net(*self.x.split(SIZES, 1), said=other) - all_four).abs().amax((1, 2)) > .01
                self.assertEqual(changed.tolist(), [k > n for k in range(4)])
        with self.assertRaises(ValueError):
            EntityModel(blocks=4, moves=4)

    def test_later_moves(self):
        """Labels of the next moves come from the same player's next rows, turn in the mirror with their row, and are learned."""
        rng, row = np.random.default_rng(0), np.array([5, 3, 4, 4, 6, 9, 10, 11, 5, 5])
        player, moves = np.array([0, 0, 0, 1, 0, 0, 0, 0, 1, 0], np.uint8), rng.integers(279, size=(10, 12)).astype(np.int16)
        odds = rng.dirichlet(np.ones(12), 10).astype(np.float16)
        with tempfile.TemporaryDirectory() as folder:
            for name, values in {"row": row.astype(np.int32), "perspective": player, "moves": moves, "odds": odds}.items():
                np.save(Path(folder) / f"{name}.npy", values)
            (Path(folder) / "manifest.json").write_text(json.dumps({"replays": [{"start": 0, "length": 10}, {"start": 10, "length": 5}]}))
            some = np.array([1, 3, 0, 5, 6])  # rows 3, 4 of the other player, 5, 9, which is the last of its game, and 10. Row 5 is there twice
            ids, chances = following(Path(folder), some, 3)
        wanted = [[2, 0, 4], [8, -1, -1], [4, -1, -1], [-1, -1, -1], [7, -1, -1]]
        for k, places in enumerate(wanted):
            for n, place in enumerate(places):
                np.testing.assert_array_equal(chances[k, n], odds[place] if place >= 0 else 0)
                if place >= 0:
                    np.testing.assert_array_equal(ids[k, n], moves[place])

        mirror = Mirror(load_action_table(), PAD_XY)
        ids, chances = torch.from_numpy(moves[:9]).long(), torch.from_numpy(odds[:9]).float()
        later = ids[:, None].roll(1, 0), chances[:, None].roll(1, 0)
        torch.manual_seed(1)
        x, *_, (turned, left) = mirror(self.x[:9].split(SIZES, 1), ids, chances, later=later)
        chosen = (x[0] != self.x[:9, :26]).any(1)
        self.assertTrue(0 < chosen.sum() < 9)
        for k in range(9):
            torch.testing.assert_close(turned[k], mirror.move[later[0][k]] if chosen[k] else later[0][k])
            torch.testing.assert_close(left[k], later[1][k] * mirror.has_image[later[0][k]] if chosen[k] else later[1][k])

        # The third move repeats the second, and only who is told the second can know it
        first, second = torch.full((64, 1), 7), torch.randint(20, (64, 1))
        batch = ObservationBatch(self.x.split(SIZES, 1), first[:, 0], first, torch.ones(64, 1), *[None] * 5,
                                 later=(torch.stack([second, second, first], 1), torch.ones(64, 3, 1) * (torch.arange(3)[None, :, None] < 2)))
        net = EntityModel(width=64, blocks=(5,), decoder=1, moves=4).scale_to(self.x)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            Optimise(1, 64, lambda _: [batch] * 60, net, "cpu", checkpoint_prefix=f"{folder}/a", muon=True, lr=5e-3, average=.1)
        with torch.no_grad():
            chances = net(*batch.objects, said=torch.cat((first, second, second), 1)).softmax(-1)
        self.assertGreater(chances[0, :, 7].mean(), .9)
        self.assertGreater(chances[2].gather(1, second).mean(), .8)
        self.assertLess(chances[3, :, 7].mean(), .5)  # a move whose row is missing teaches nothing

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
