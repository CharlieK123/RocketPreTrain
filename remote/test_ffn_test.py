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
from ffn_test import DECODERS, EIT, ON_OUR_KERNELS, RIVALS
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


def small_pc(tmp):
    """A small copy of the PC with everything that ffn_test.py needs."""
    pc = SmallPC(tmp, 4)
    collect_nexto(pc.root / "data", 300)
    plain_labels(pc.root / "data")
    for i in range(4, 11):  # the shard that checks the bots is number 10
        if i == 10:
            write_shard(pc.inner / "data", make_late(drive(i)), i)
    subprocess.run([sys.executable, str(REPO / "remote/prepare_shards.py"), "--device", "cpu"], cwd=pc.root, env=pc.env, check=True)
    pc.command = [sys.executable, str(REPO / "remote/ffn_test.py"), "--device", "cpu", "--workers", "2", "--games", "4", "--match-steps", "40", "--steps", "8"]
    return pc


def big_run_bot(pc):
    from errand import ErrandNet
    torch.save({"tanks": ErrandNet().state_dict(), "shards": [0, 1, 2]}, pc.inner / "checkpoint_v4_all-improvements-with-Nexto-plain_all-mean_20.pt")


class Job(unittest.TestCase):
    def test_whole_job(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = small_pc(tmp)
            self.assertIn("the big run bot is missing", pc.run(code=1))
            big_run_bot(pc)
            self.assertTrue(any((pc.inner / "data/processed").rglob("shard_00010")))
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


class Decoders(unittest.TestCase):
    def test_whole_job(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = small_pc(tmp)
            big_run_bot(pc)

            def five(kind, turn=1, piece=8):
                return pc.inner / f"checkpoint_five-tokens_{kind.replace(' ', '-')}_{turn}-mean_{piece}.pt"

            def saved(name):
                return json.loads((pc.inner / f"five_tokens-{name}.json").read_text())

            def goals():
                """Of each network against the EiT."""
                return {kind: match["goals"] for key, match in saved("matches").items() for kind in kinds[1:] if [bot.split(" ")[0] for bot in key.split(" | ")[:2]] == [five(EIT).name, five(kind).name]}

            before, kinds = pc.files(), list(DECODERS)
            pc.stop_after(five("1 and 3", 1, 3), "--decoders")  # the window is closed in the middle of the third training
            out = pc.run("--decoders")
            self.assertNotIn(f"Training: {EIT}, round 1", out)
            self.assertNotIn("Training: separate FFN, round 1", out)
            self.assertIn("Training: 1 and 3, round 1", out)
            self.assertNotIn("Short training test", out)
            scores = {EIT: 0, **goals()}
            self.assertEqual(set(scores), set(kinds))

            first, second = sorted(kinds, key=scores.get, reverse=True)[:2]
            close = scores[first] - scores[second] <= .5
            best, more = saved("notes")["longer 1"]
            wanted = [five(kind) for kind in (*kinds, f"{best} for longer")] + [five(kind, 2) for kind in (first, second) if close]
            self.assertEqual(sorted(p.name for p in pc.inner.glob("checkpoint_five*")), sorted(p.name for p in wanted))
            pairs = {frozenset((five(EIT), five(kind))) for kind in (*kinds[1:], f"{best} for longer")} | {frozenset((five(first), five("separate FFN")))} | {frozenset(map(five, pair)) for pair in RIVALS}
            pairs = {pair for pair in pairs | ({frozenset((five(first, turn), five(second, turn))) for turn in (1, 2)} if close else set()) if len(pair) == 2}
            self.assertEqual({frozenset(pc.inner / bot.split(" ")[0] for bot in key.split(" | ")[:2]) for key in saved("matches")}, pairs)
            self.assertGreaterEqual(more, 1)
            self.assertEqual(int(torch.load(five(f"{best} for longer"), weights_only=True)["optimizer"]["state"][0]["step"]), 8 * more)

            def ranking(out):
                lines = re.findall(r"^ *\d+\. (\S.*?)  +(?:([+-][\d.]+) \([\d.]+\)|the opponent) +[\d,]+ +[\d,]+ +[\d,]+$", out.split("=== Ranking")[-1], re.M)
                return [(names[kind], goals) for kind, goals in lines]

            names = {kind.replace("EiT with 3 blocks", "EiT-3").replace(EIT, "EiT-4"): kind for kind in kinds}
            short = {kind: name for name, kind in names.items()}

            ranks = ranking(out)
            self.assertEqual([kind for kind, _ in ranks], sorted(kinds, key=scores.get, reverse=True))
            for kind, printed in ranks:
                self.assertAlmostEqual(float(printed or 0), scores[kind], delta=.006)
            self.assertIn(f"Level with the best: {', '.join(short[kind] for kind, _ in ranks if scores[first] - scores[kind] <= .5)}. Fastest of these: ", out)
            for a, b in RIVALS:
                a, b = short[a], short[b]
                self.assertRegex(out.split("=== Ranking")[-1], rf"(?m)^Against each other(, two trainings of both)?: ({a} v {b}|{b} v {a}) ")
            self.assertEqual("Against each other, two trainings of both: " in out, close)
            self.assertIn(f"\n{short[best]} after as many minutes of training as EiT-4: ", out)
            self.assertNotIn("It was chosen from these alone", out)
            after = pc.files()
            self.assertEqual({k: after[k] for k in before}, before)
            out = pc.run("--decoders")
            self.assertNotIn("=== Training", out)
            self.assertNotIn("=== Matches", out)
            self.assertEqual(ranking(out), ranks)
            self.assertEqual(pc.files(), after)

            # A network that joins the list when all others are through, and the choice for the longer training was made by the code before this
            new, notes = next(kind for kind in kinds[2:] if kind not in (first, second, best)), saved("notes")
            for part in notes["rows a second"], notes["moves a second"]:
                del part[new]
            del notes["longer 1 of"], notes["losses"][five(new).name]
            (pc.inner / "five_tokens-notes.json").write_text(json.dumps(notes))
            (pc.inner / "five_tokens-matches.json").write_text(json.dumps({key: match for key, match in saved("matches").items() if five(new).name not in key}))
            five(new).unlink()
            out = pc.run("--decoders")
            trained = re.findall(r"=== Training: (.*?), round (\d)", out)
            self.assertEqual(trained[0], (new, "1"))
            self.assertTrue(all(turn == "2" for _, turn in trained[1:]), trained)  # it can be one of the best two now
            self.assertEqual(saved("notes")["longer 1"], [best, more])
            self.assertIn(f"It was chosen from these alone: {', '.join(short[kind] for kind in kinds[1:] if kind != new)}.", out)


NO_CARD = """import runpy, sys
import model.train as T
usual = T.Optimise
def Optimise(card=False, **more):
    start = sum(w.double().abs().sum().item() for w in more["model"].state_dict().values())
    print(f"Kernels: {card} | Start: {start:.3f}", flush=True)  # scale_to can differ in the last digit from call to call
    usual(**more)
T.Optimise, sys.argv = Optimise, sys.argv[1:]
sys.path.insert(0, sys.argv.pop(0))
runpy.run_path(sys.argv[0], run_name="__main__")
"""


class OnOurKernels(unittest.TestCase):
    def test_whole_job(self):
        """There is no graphics card here, so the trainer only says which kernels it was asked for. test_card.py tests the kernels."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = small_pc(tmp)
            big_run_bot(pc)
            pc.command = [sys.executable, "-c", NO_CARD, str(HERE), *pc.command[1:]]
            out = pc.run("--card", "1-and-3-with-own-keys")
            kinds = [f"1 and 3 with own keys{name}" for name in ("", *ON_OUR_KERNELS)]
            self.assertEqual(re.findall(r"=== Training: (.*?), round 1", out), kinds)
            for part, kernels in zip(out.split("=== Training: ")[1:], ("False", "{'half': torch.bfloat16}", "{'half': torch.float16}")):
                self.assertEqual(set(re.findall(r"Kernels: (.*) [|] Start", part)), {kernels})
            self.assertEqual(len(set(re.findall(r"Start: (.*)", out))), 1)  # all from the same weights
            files = [pc.inner / f"checkpoint_five-tokens_{kind.replace(' ', '-')}_1-mean_8.pt" for kind in kinds]
            self.assertEqual(sorted(pc.inner.glob("checkpoint_five*")), sorted(files))
            self.assertEqual([[bot.split(" ")[0] for bot in key.split(" | ")[:2]] for key in json.loads((pc.inner / "five_tokens-matches.json").read_text())],
                             [[files[0].name, file.name] for file in files[1:]])
            self.assertNotIn("Ranking", out)


if __name__ == "__main__":
    unittest.main()
