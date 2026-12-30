"""Run ffns_alike.py on a small copy of the PC, and check it with FFNs whose likeness is known."""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ffns_alike import ENTITIES, PAIRS, inputs, look, loss_of
from main import Model
from test_all_improvements import SmallPC, collect_nexto, plain_labels
from test_clean_shards import make_late
from test_retrain import REPO, drive, write_shard


class Look(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Model(sight=True, fine=True, ffn="own", blocks=2, width=64).eval()
        self.batches = [([torch.randn(n, size) for size in (26, 22, 9, 7, 170)], torch.randint(279, (n, 4)), torch.full((n, 4), .25)) for n in (120, 80)]
        self.ffn = self.model.transformer.blocks[1].fwd

    def test_known_likeness(self):
        """The opponent has the own car's FFN with another bias, the ball has it with the opposite sign."""
        with torch.no_grad():
            for layers in self.ffn.up, self.ffn.down:
                for other in 1, 2:
                    layers[other].load_state_dict(layers[0].state_dict())
            self.ffn.down[1].bias += 1
            self.ffn.down[2].weight *= -1
        before = loss_of(self.model, self.batches)
        base, tables, rises = look(self.model, self.batches)
        self.assertEqual(base, before)
        self.assertEqual(loss_of(self.model, self.batches), before)  # all is put back
        for i, j, value in (0, 1, 1), (1, 0, 1), (0, 2, -1), (1, 2, -1), (3, 3, 1):
            self.assertAlmostEqual(tables[1][i, j].item(), value, places=4)
        for i, j in (3, 4), (0, 3), (4, 1):  # each drawn for itself
            self.assertLess(abs(tables[1][i, j].item()), .3)
        self.assertNotEqual(rises[1, 1, 0], 0)
        with torch.no_grad():
            self.ffn.down[1].bias -= 1
        base, _, rises = look(self.model, self.batches)
        for swap in (1, 0, 1), (1, 1, 0):
            self.assertAlmostEqual(rises[swap], 0, delta=1e-5)  # but for rounding
        self.assertNotEqual(rises[0, 0, 1], 0)
        self.assertNotEqual(rises["all", 0, 1], 0)

    def test_constant_and_swapped_by_hand(self):
        base, _, rises = look(self.model, self.batches)
        x = torch.cat(inputs(self.model, self.batches)[1])
        before = {name: w.clone() for name, w in self.ffn.state_dict().items()}
        with torch.no_grad():
            mean = self.ffn(x)[:, 2].mean(0)
            self.ffn.down[2].weight.zero_()
            self.ffn.down[2].bias.copy_(mean)
            self.assertAlmostEqual(loss_of(self.model, self.batches) - base, rises[1, 2, "constant"], places=5)
            self.assertAlmostEqual(rises["later", 2, "constant"], rises[1, 2, "constant"], places=6)  # there are two blocks
            self.ffn.load_state_dict(before)
            means = self.ffn(x).mean(0)
            for i in range(1, 5):
                self.ffn.down[i].weight.zero_()
                self.ffn.down[i].bias.copy_(means[i])
            self.assertAlmostEqual(loss_of(self.model, self.batches) - base, rises[1, "others", "constant"], places=5)
            self.ffn.load_state_dict(before)
            for layers in self.ffn.up, self.ffn.down:
                layers[0].load_state_dict(layers[4].state_dict())
            self.assertAlmostEqual(loss_of(self.model, self.batches) - base, rises[1, 0, 4], places=5)


class Job(unittest.TestCase):
    def test_whole_job(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = SmallPC(tmp, 1)
            collect_nexto(pc.root / "data", 300)
            plain_labels(pc.root / "data")
            write_shard(pc.inner / "data", make_late(drive(10)), 10)
            subprocess.run([sys.executable, str(REPO / "remote/prepare_shards.py"), "--device", "cpu"], cwd=pc.root, env=pc.env, check=True)
            pc.command = [sys.executable, str(REPO / "remote/ffns_alike.py"), "--device", "cpu", "--rows", "300"]
            torch.manual_seed(0)
            pc.older(pc.inner / "checkpoint_v4_all-improvements-with-Nexto-plain_all-mean_20.pt", int(760e6), {"average": Model(sight=True, fine=True, blocks=1, width=64).state_dict(), "shards": [0, 1]})
            self.assertIn("there is no bot", pc.run(code=1))
            for n in 1, 8, 20:
                pc.older(pc.inner / f"checkpoint_v4_all-improvements-with-Nexto-plain-own-FFNs_all-mean_{n}.pt", n * int(38e6),
                         {"average": Model(sight=True, fine=True, ffn="own", blocks=3, width=64).state_dict(), "shards": [0, 1]})
            before = pc.files()
            out = pc.run()
            self.assertEqual(pc.files(), before)
            self.assertEqual([re.sub(r"on [\d,]+ rows", "on {} rows", line) for line in re.findall(r"^=== (.*)$", out, re.M)], [f"big run bot own FFNs 2 shards {rows}M rows on {{}} rows of {what}" for rows in (38, 760)
                                                                           for what in ("people's play in games that none has seen", "Nexto's own play in matches that none has seen")])
            self.assertEqual(len(re.findall(rf"^  block \d(?: +-?\d\.\d\d){{{len(PAIRS)}}}$", out, re.M)), 4 * 3)
            self.assertEqual(len(re.findall(rf"^  (?:block \d|from 2 on|all blocks)(?: +[+-]\d+\.\d{{4}}){{{len(ENTITIES) + 1}}}$", out, re.M)), 4 * 5)
            self.assertEqual(len(re.findall(r"^  (?:own car|opponent|ball|game|pads) .*[+-]\d+\.\d{4}", out, re.M)), 4 * 4 * 5)


if __name__ == "__main__":
    unittest.main()
