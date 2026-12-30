"""python test_ffn_test.py: the networks with an FFN for each entity, and ffn_test.py on a small copy of the PC."""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
from ffn_test import DECODERS, EIT
from main import Model
from model.light import network_of
from model.modules import MLP, Block, CorrectedFFN, EntityAttention, EntityFFN, SplitFFN
from model.muon import Muon
from test_all_improvements import SmallPC, collect_nexto, plain_labels
from test_clean_shards import make_late
from test_retrain import REPO, drive, write_shard
from test_sight import SIZES, rows


class Networks(unittest.TestCase):
    def test_own(self):
        """Each entity passes a network of its own, and nobody else's."""
        torch.manual_seed(0)
        net, x = EntityFFN(16, 64), torch.randn(7, 5, 16)
        alone = []
        for i in range(5):
            one = MLP(16, 64, 16)
            one.fc1, one.fc2 = net.up[i], net.down[i]
            alone.append(one(x[:, i]))
        torch.testing.assert_close(net(x), torch.stack(alone, 1))
        net(x)[:, 3].sum().backward()
        self.assertEqual([bool(layer.weight.grad.any()) for layer in net.up], [False, False, False, True, False])

    def test_common(self):
        """A quarter of the hidden units of both cars and the ball are the same small network next to their own ones."""
        torch.manual_seed(0)
        net, x = EntityFFN(16, 64, common=16), torch.randn(7, 5, 16)
        self.assertEqual([len(layer.weight) for layer in net.up], [48, 48, 48, 64, 64])
        gelu, out = nn.GELU(), []
        for i in range(5):
            y = net.down[i](gelu(net.up[i](x[:, i])))
            out.append(y + net.common_down(gelu(net.common_up(x[:, i]))) if i < 3 else y)
        torch.testing.assert_close(net(x), torch.stack(out, 1))
        for i in range(5):
            net.zero_grad(set_to_none=False)
            net(x)[:, i].sum().backward()
            self.assertEqual(net.common_up.weight.grad is not None and bool(net.common_up.weight.grad.any()), i < 3)

    def test_corrected(self):
        """It starts as the shared network. Then it's an MLP for each entity whose matrices differ from the shared ones by a low rank."""
        torch.manual_seed(0)
        net, x = CorrectedFFN(16, 64, 4), torch.randn(7, 5, 16)
        torch.testing.assert_close(net(x), MLP.forward(net, x))
        for layer in [*net.up[1], *net.down[1]]:
            nn.init.normal_(layer.weight)
        alone = []
        for i in range(5):
            one = MLP(16, 64, 16)
            one.load_state_dict({name: w for name, w in net.state_dict().items() if name.startswith("fc")})
            for layer, (into, out) in (one.fc1, net.up), (one.fc2, net.down):
                layer.weight.data += out[i].weight @ into[i].weight
            alone.append(one(x[:, i]))
        torch.testing.assert_close(net(x), torch.stack(alone, 1))

    def test_start(self):
        """Every weight starts as large as in the shared network, however the hidden units are divided."""
        torch.manual_seed(0)
        shared, common = MLP(128, 512, 128), EntityFFN(128, 512, common=128)
        for name, theirs in ("fc1", [*common.up, common.common_up]), ("fc2", [*common.down, common.common_down]):
            for layer in theirs:
                self.assertAlmostEqual(float(layer.weight.std() / getattr(shared, name).weight.std()), 1, delta=.03)

    def test_bodies_first(self):
        """Both cars and the ball pass one small network, then each entity its own. Game and pads pass only their own."""
        torch.manual_seed(0)
        block, x = Block(64, 1, 256, ffn="bodies_first"), torch.randn(7, 5, 64)
        z = block.norm1(x)
        x1 = x + block.att(z, z, z)[0]
        (norm, small), out = block.first, []
        self.assertEqual(small.fc1.weight.shape, (64, 64))
        for i in range(5):
            y = x1[:, i]
            if i < 3:
                y = y + small.fc2(nn.functional.gelu(small.fc1(norm(y))))
            own = block.fwd.up[i], block.fwd.down[i]
            self.assertEqual(own[0].weight.shape, (256, 64))
            out.append(y + own[1](nn.functional.gelu(own[0](block.norm2(y)))))
        torch.testing.assert_close(block(x), torch.stack(out, 1))

    def test_split(self):
        """Both cars and the ball get the shared network plus an own one, which starts at nothing. Its size costs only its own weights something."""
        torch.manual_seed(0)
        net, x = SplitFFN(16, 64), torch.randn(7, 5, 16)
        torch.testing.assert_close(net(x)[:, :3], net.shared(x[:, :3]))
        self.assertEqual(net.size.tolist(), [0, 0, 0])
        for layer in net.own.down:
            nn.init.normal_(layer.weight)
        out, gelu = net(x), nn.GELU()
        for i in range(5):
            one, j = (net.own, i) if i < 3 else (net.others, i - 3)
            self.assertEqual(one.up[j].weight.shape, (32 if i < 3 else 64, 16))
            own = one.down[j](gelu(one.up[j](x[:, i])))
            torch.testing.assert_close(out[:, i], own + net.shared(x[:, i]) if i < 3 else own)
            if i < 3:
                torch.testing.assert_close(net.size[i], own.square().mean() / net.shared(x[:, i]).square().mean())
        net.size.sum().backward()
        self.assertEqual({name.split(".")[0] for name, w in net.named_parameters() if w.grad is not None}, {"own"})

    def test_first(self):
        """In the first 3 blocks both cars and the ball pass the same network, and game and pads one each. In the others each has its own."""
        torch.manual_seed(0)
        blocks, x = Model(ffn="first3").transformer.blocks, torch.randn(7, 5, 256)
        self.assertEqual([len(block.fwd.up) for block in blocks], [3, 3, 3, 5, 5, 5, 5, 5])
        for block, whose in (blocks[2], (0, 0, 0, 1, 2)), (blocks[3], range(5)):
            net = block.fwd
            torch.testing.assert_close(net(x), torch.stack([net.down[n](nn.functional.gelu(net.up[n](x[:, i]))) for i, n in enumerate(whose)], 1))

    def test_attention(self):
        """With the same weights for all entities it's PyTorch's own attention. What an entity asks for, and what it shows, is its own."""
        torch.manual_seed(0)
        usual, net, x = nn.MultiheadAttention(64, 4, batch_first=True), EntityAttention(64, 4), torch.randn(7, 5, 64)
        started = [layer.weight.std().item() / usual.in_proj_weight.std().item() for layer in net.look]
        self.assertTrue(all(.95 < size < 1.05 for size in started), started)
        nn.init.normal_(usual.in_proj_bias)
        for look, out in zip(net.look, net.out):
            look.weight.data, look.bias.data = usual.in_proj_weight.data.clone(), usual.in_proj_bias.data.clone()
            out.load_state_dict(usual.out_proj.state_dict())
        torch.testing.assert_close(net(x), usual(x, x, x, need_weights=False)[0], atol=1e-5, rtol=1e-4)
        before = net(x)
        net.look[2].weight.data[:64] *= 2  # what the ball asks
        changed = (net(x) - before).abs().amax((0, 2)) > 1e-4
        self.assertEqual(changed.tolist(), [False, False, True, False, False])
        net.look[2].weight.data[128:] *= 2  # what the ball tells
        self.assertTrue(((net(x) - before).abs().amax((0, 2)) > 1e-4).all())

        both = Model(sight=True, fine=True, width=128, blocks=3, ffn="own", attention="own")
        again = network_of(both.state_dict())
        again.load_state_dict(both.state_dict())
        self.assertEqual(sum(w.numel() for w in again.parameters()), sum(w.numel() for w in both.parameters()))

    def test_whole(self):
        """Saved weights say which network they belong to, Muon turns all of their matrices, and the usual network is as before."""
        x = rows(64)[0]
        size = {}
        for ffn in "shared", "own", "bodies", "corrected", "bodies_first", "split", "first3":
            torch.manual_seed(1)
            net = Model(sight=True, fine=True, ffn=ffn).scale_to(x).eval()
            again = network_of(net.state_dict())
            again.load_state_dict(net.state_dict())
            torch.testing.assert_close(again.eval()(*x.split(SIZES, 1)), net(*x.split(SIZES, 1)))
            size[ffn] = sum(w.numel() for w in net.parameters())
            self.assertEqual({w.ndim for w in Muon(net.parameters()).param_groups[0]["params"]}, {2})
            before = [w.detach().clone() for w in net.parameters()]
            learner = Muon(net.parameters(), lr=1e-3)
            net(*x.split(SIZES, 1)).logsumexp(1).mean().backward()
            learner.step()
            self.assertTrue(all(w.grad is not None and not torch.equal(w, old) for w, old in zip(net.parameters(), before) if w.ndim == 2))
        self.assertEqual({name: round(n / 1e6, 1) for name, n in size.items()}, {"shared": 7.1, "own": 23.9, "bodies": 21.8, "corrected": 10.4, "bodies_first": 25.0, "split": 21.8, "first3": 20.8})
        self.assertEqual(sum(w.numel() for w in Model().parameters()), 7049755)


class Job(unittest.TestCase):
    def test_whole_job(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = SmallPC(tmp, 4)
            collect_nexto(pc.root / "data", 300)
            plain_labels(pc.root / "data")
            subprocess.run([sys.executable, str(REPO / "remote/prepare_shards.py"), "--device", "cpu"], cwd=pc.root, env=pc.env, check=True)
            ten = pc.inner / "data/processed"
            pc.command = [sys.executable, str(REPO / "remote/ffn_test.py"), "--device", "cpu", "--workers", "2", "--games", "4", "--match-steps", "40", "--steps", "8"]
            self.assertIn("the big run bot is missing", pc.run(code=1))

            from errand import ErrandNet
            big = pc.inner / "checkpoint_v4_all-improvements-with-Nexto-plain_all-mean_20.pt"
            torch.save({"tanks": ErrandNet().state_dict(), "shards": [0, 1, 2]}, big)
            for i in range(4, 11):  # the shard that checks the bots is number 10
                if i == 10:
                    write_shard(pc.inner / "data", make_late(drive(i)), i)
            subprocess.run([sys.executable, str(REPO / "remote/prepare_shards.py"), "--device", "cpu"], cwd=pc.root, env=pc.env, check=True)
            self.assertTrue(any(ten.rglob("shard_00010")))
            before = pc.files()

            def bot(kind, turn, piece=8):
                return pc.inner / f"checkpoint_ffn-test_{kind}_{turn}-mean_{piece}.pt"

            pc.stop_after(bot("own-FFNs", 1, 3))
            out = pc.run()
            self.assertNotIn("Training: shared FFN, round 1", out)
            self.assertIn("Training: own FFNs, round 1", out)
            self.assertNotIn("Short training test", out)
            shared, own, common, low, wide = "shared FFN", "own FFNs", "own and common", "shared FFN and low rank", "shared FFN 448 wide"

            def trained():
                return sorted(p.name for p in pc.inner.glob("checkpoint_ffn*"))

            def end(out):
                """The matches and the lines on the losses under the last headline."""
                end = out.split("=== Results so far")[-1]
                return (re.findall(r"(\S.*?) 1 network alone at temperature 0.5 v (\S.*?) 1 network alone at temperature 0.5 +won", end),
                        re.findall(r"^(\S.*) 1 +\d+\.\dM +[\d,]+   loss \d+\.\d+, agreed", end, re.M))

            self.assertEqual(trained(), sorted(bot(kind.replace(" ", "-"), 1).name for kind in (shared, own, common)))
            self.assertEqual(end(out), ([(own, shared), (common, shared)], [shared, own, common]))
            out = pc.run("--more", "--trial", "first3", "split", "--fitted")
            split, first, small, big = "shared plus own FFNs", "3 shared blocks then own FFNs", "fitted with 4 blocks", "fitted with 8 blocks"
            kinds = [kind.replace(" ", "-") for kind in (shared, own, common, low, wide, split, first, small, big)]
            self.assertEqual(trained(), sorted(bot(kind, 1).name for kind in kinds))
            saved = [torch.load(bot(kind, 1), weights_only=True) for kind in kinds]
            self.assertEqual({int(s["optimizer"]["state"][0]["step"]) for s in saved}, {8})
            self.assertEqual([len(s["average"]["encoder.ball_encoder.fc2.weight"]) for s in saved[:7]], [256, 256, 256, 256, 448, 256, 256])
            self.assertEqual([len(network_of(s["average"]).blocks) for s in saved[7:]], [4, 8])
            self.assertEqual(end(out), ([(own, shared), (common, shared), (common, own), (low, shared), (low, own), (wide, shared), (wide, own), (first, own), (split, first), (split, own),
                                         (small, first), (small, split), (small, own), (big, first), (big, split), (big, small), (big, own)],
                                        [shared, own, common, low, wide, split, first, small, big]))
            self.assertRegex(out, rf"{re.escape(split)} 1: The own part next to the shared one: own car \d+%, other car \d+%, ball \d+%, from \d+% to \d+% in the blocks")

            after = pc.files()
            self.assertEqual({k: after[k] for k in before}, before)
            shutil.copy(bot("own-FFNs", 1), bot("own-FFNs", 1, 7))  # the window was closed before this one was deleted
            out = pc.run("--more", "--trial", "first3", "split", "--fitted")  # nothing is left to do
            self.assertNotIn("=== Training", out)
            self.assertNotIn("=== Matches", out)
            self.assertEqual(pc.files(), after)

            pc.stop_after(bot("shared-FFN", 2), "--rounds", "2")  # another round starts from other weights
            first, second = (torch.load(bot("shared-FFN", turn), weights_only=True)["model"]["transformer.policy.fc2.weight"] for turn in (1, 2))
            self.assertFalse(torch.allclose(first, second, atol=.02))

            def five(kind, piece=8):
                return pc.inner / f"checkpoint_five-tokens_{kind.replace(' ', '-')}_1-mean_{piece}.pt"

            before = pc.files()
            pc.stop_after(five("1 and 3", 3), "--decoders")  # the window is closed in the middle of the third training
            out = pc.run("--decoders")
            self.assertNotIn(f"Training: {EIT}, round 1", out)
            self.assertNotIn("Training: separate FFN, round 1", out)
            self.assertIn("Training: 1 and 3, round 1", out)
            self.assertNotIn("Short training test", out)
            best, more = json.loads((pc.inner / "five_tokens-notes.json").read_text())["longer 1"]
            played = {name.split(" | ")[1]: match["goals"] for name, match in json.loads((pc.inner / "five_tokens-matches.json").read_text()).items()}
            kinds = [*DECODERS, f"{best} for longer"]
            goals = {kind: next(goals for name, goals in played.items() if name.startswith(five(kind).name)) for kind in kinds[1:]}
            self.assertEqual(len(played), len(goals))
            self.assertGreaterEqual(more, 1)
            self.assertEqual(sorted(p.name for p in pc.inner.glob("checkpoint_five*")), sorted(five(kind).name for kind in kinds))
            self.assertEqual(end(out), ([(kind, EIT) for kind in kinds[1:]], kinds))
            longer = torch.load(five(kinds[-1]), weights_only=True)
            self.assertEqual(int(longer["optimizer"]["state"][0]["step"]), 8 * more)
            after = pc.files()
            self.assertEqual({k: after[k] for k in before}, before)
            out = pc.run("--decoders")
            self.assertNotIn("=== Training", out)
            self.assertNotIn("=== Matches", out)
            self.assertEqual(pc.files(), after)


if __name__ == "__main__":
    unittest.main()
