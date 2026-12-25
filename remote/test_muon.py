"""Tests for model/muon.py and its switch in model/train.py."""
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import Model
from model.light import Light
from model.muon import Muon, orthogonal
from model.train import Optimise

PARTS = 26, 22, 9, 7, 170


def plays(steps, rows=256):
    """Made-up rows whose move follows from the ball and the speed, for Optimise."""
    pick = torch.randn(234, 279, generator=torch.Generator().manual_seed(1))

    def batches(epoch):
        g = torch.Generator().manual_seed(10 + epoch)
        for _ in range(steps):
            x = torch.randn(rows, 234, generator=g)
            odds, ids = (x @ pick / 8).softmax(-1).topk(16)
            yield SimpleNamespace(objects=x.split(PARTS, -1), top1=ids[:, 0], topk_ids=ids, soft_target_probs=odds / odds.sum(-1, keepdim=True))
    return batches


class TestMuon(unittest.TestCase):
    def test_all_directions_equally_long(self):
        for shape in (64, 256), (256, 64), (100, 100):
            g = torch.randn(3, *shape) @ torch.diag(torch.logspace(0, -1, shape[1]))
            length = torch.linalg.svdvals(orthogonal(g))
            self.assertGreater(length.median(), .6)
            self.assertLess(length.max(), 1.35)
            # and it turns nothing round: every matrix still points the way of its own update
            self.assertTrue(((orthogonal(g) * g).sum((1, 2)) > 0).all())
            for one, alone in zip(orthogonal(g), g):
                self.assertTrue(torch.allclose(one, orthogonal(alone[None])[0], atol=.02))

    def test_the_rest_is_adamw(self):
        ours, theirs = (torch.nn.LayerNorm(8) for _ in range(2))
        a, b = Muon(ours.parameters(), lr=1e-2), torch.optim.AdamW(theirs.parameters(), lr=1e-2, weight_decay=0)
        x = torch.randn(5, 8)
        for _ in range(20):
            for net, optim in (ours, a), (theirs, b):
                optim.zero_grad()
                (net(x) ** 3 - x).square().mean().backward()
                optim.step()
        for p, q in zip(ours.parameters(), theirs.parameters()):
            self.assertTrue(torch.allclose(p, q, atol=1e-5))

    def test_takes_every_weight_of_both_networks(self):
        for net in Model(), Light(64):
            optim = Muon(net.parameters(), lr=1e-2)
            self.assertEqual(sum(p.numel() for g in optim.param_groups for p in g["params"]), sum(p.numel() for p in net.parameters()))
            before = [p.detach().clone() for p in net.parameters()]
            net(*torch.randn(32, 234).split(PARTS, -1)).float().log_softmax(-1)[:, :9].mean().backward()
            start = time.perf_counter()
            optim.step()
            print(f"{type(net).__name__}: a step takes {1000 * (time.perf_counter() - start):.0f} ms here")
            self.assertTrue(all(torch.isfinite(p).all() for p in net.parameters()))
            self.assertTrue(all((p != q).any() for p, q in zip(net.parameters(), before)))

    def test_training(self):
        """It learns, a stopped training goes on exactly where it was, and the steps can be read from the checkpoint."""
        with tempfile.TemporaryDirectory() as tmp:
            def learn(name, epochs, **more):
                torch.manual_seed(0)
                net = Light(128).scale_to(torch.randn(500, 234))
                Optimise(epochs, 256, plays(60), net, device="cpu", log_every=30, checkpoint_prefix=f"{tmp}/{name}", average=.1,
                         **{"muon": True, "lr": 1e-2, "rate": lambda rows: min(1, (rows + 256) / 2560) * (1.02 - rows / (2 * 60 * 256)), **more})
                return torch.load(f"{tmp}/{name}_{epochs}.pt", weights_only=True)

            def loss(saved):
                net = Light(128)
                net.load_state_dict(saved["model"])
                total = 0
                for batch in plays(5)(99):
                    total -= (net(*batch.objects).log_softmax(-1).gather(-1, batch.topk_ids) * batch.soft_target_probs).sum(-1).mean().item() / 5
                return total
            whole = learn("whole", 2)
            self.assertEqual(int(whole["optimizer"]["state"][0]["step"]), 120)
            self.assertLess(loss(whole), math.log(279) - .5)
            learn("parts", 1)
            again = learn("parts", 2, go_on=f"{tmp}/parts_1.pt")
            for kind in "model", "average":
                for name, w in whole[kind].items():
                    self.assertTrue(torch.equal(w, again[kind][name]), f"{kind} {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
