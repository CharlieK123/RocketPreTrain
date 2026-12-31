"""Run top_moves.py on a small copy of the PC, and check its numbers against a count by hand and against the training's own loss."""
import itertools
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import Model
from test_all_improvements import SmallPC, collect_nexto, plain_labels
from test_clean_shards import make_late
from test_retrain import REPO, drive, write_shard
from top_moves import LIKELIEST, look


class Look(unittest.TestCase):
    def test_by_hand(self):
        """The same as a row after the other, and rows before the first touch don't count."""
        rng, batches, by_hand = np.random.default_rng(0), [], []
        for n in 50, 30:
            x, logits = np.zeros((n, 234), np.float32), rng.normal(0, 2, (n, 279)).astype(np.float32)
            x[:, 59] = rng.random(n) < .8
            moves = np.stack([rng.permutation(279)[:12] for _ in range(n)])
            odds = np.sort(rng.random((n, 12)), 1)[:, ::-1] * .08
            batches.append(SimpleNamespace(objects=(torch.from_numpy(x), torch.from_numpy(logits)), topk_ids=torch.from_numpy(moves), top1=torch.from_numpy(moves[:, 0]),
                                           soft_target_probs=torch.from_numpy(odds.copy()).half()))
            for z, m, q in zip(logits[x[:, 59] > .5], moves[x[:, 59] > .5], odds[x[:, 59] > .5]):
                p, sharp, q = np.exp(z) / np.exp(z).sum(), np.exp(2 * z) / np.exp(2 * z).sum(), q / q.sum()
                order = np.argsort(-z)
                by_hand.append([-(q * np.log(p[m])).sum(), -(q * np.log(q)).sum(), *(m[0] in order[:k] for k in LIKELIEST),
                                *(v[order[:k]].sum() for v in (p, sharp) for k in LIKELIEST), *(q[:k].sum() for k in LIKELIEST)])
        loss, entropy, *rest, rows = look(lambda x, logits: logits, batches)
        self.assertEqual(rows, len(by_hand))
        np.testing.assert_allclose([loss, entropy, *itertools.chain(*rest)], np.mean(by_hand, 0), atol=2e-3)


class Job(unittest.TestCase):
    def test_whole_job(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = SmallPC(tmp, 1)
            collect_nexto(pc.root / "data", 300)
            plain_labels(pc.root / "data")
            write_shard(pc.inner / "data", make_late(drive(10)), 10)
            subprocess.run([sys.executable, str(REPO / "remote/prepare_shards.py"), "--device", "cpu"], cwd=pc.root, env=pc.env, check=True)
            pc.command = [sys.executable, str(REPO / "remote/top_moves.py"), "--device", "cpu"]
            self.assertIn("there is no bot", pc.run(code=1))
            for name, n, rows, ffn in (("with-Nexto_10", 4, 39e6, "shared"), ("with-Nexto-plain_all", 16, 608e6, "shared"), ("with-Nexto-plain_all", 20, 760e6, "shared"),
                                       ("with-Nexto-plain-own-FFNs_all", 8, 304e6, "own"), ("with-Nexto-plain-own-FFNs_all", 12, 456e6, "own")):
                torch.manual_seed(n)
                bot = Model(sight=True, fine=True, ffn=ffn).state_dict()
                pc.older(pc.inner / f"checkpoint_v4_all-improvements-{name}-mean_{n}.pt", int(rows), {"average": bot, "shards": [0, 1]} if name.endswith("all") else {"average": bot})
            before = pc.files()
            out = pc.run()
            self.assertEqual(pc.files(), before)
            names = ["current best 39M rows", "big run bot 2 shards 760M rows", "big run bot own FFNs 2 shards 456M rows"]
            self.assertEqual(re.findall(r"^(\S.* rows) +\d+\.\d{4}$", out, re.M), 2 * names)
            self.assertEqual(len(re.findall(r"^  \S.*?(?: +\d+\.\d%){4}$", out, re.M)), 2 * 3 * 3)
            people, nexto = (float(v) for v in re.findall(r"own entropy is (\d+\.\d+)", out))
            self.assertAlmostEqual(nexto, np.log(12), places=3)  # its 12 moves are always as likely here
            self.assertLess(people, np.log(12))
            # The loss is the one that the training prints.
            check = ("import sys, itertools; sys.path[:0] = [sys.argv[1], sys.argv[1] + '/remote']\n"
                     "import all_improvements as A; from every_play import Plays; from prepare_shards import FOLDER; from retrain_v4 import find_data\n"
                     "d = find_data(); plays = Plays([d / FOLDER / 'shard_00010'], best=True, plans=(True, False), air=False, device='cpu')\n"
                     "print(f\"{A.foresight(d.parent / 'checkpoint_v4_all-improvements-with-Nexto-plain_all-mean_20.pt', itertools.islice(plays(0), 64))[1][0]:.4f}\")")
            loss = subprocess.run([sys.executable, "-c", check, str(REPO)], cwd=pc.root, env=pc.env, check=True, capture_output=True, text=True).stdout.split()[-1]
            self.assertIn(f"{names[1]:44}{float(loss):8.4f}", out)


if __name__ == "__main__":
    unittest.main()
