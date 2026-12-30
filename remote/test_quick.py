"""quick.py on the processor: the same numbers and gradients, one graph for any number of rows, and nothing else changes."""
import copy
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import torch  # noqa: E402
from torch._dynamo.utils import counters  # noqa: E402

from model.foresee import Agent  # noqa: E402
from quick import quick  # noqa: E402
from test_ppo_test import some_rows  # noqa: E402


class Quick(unittest.TestCase):
    def test_same_bot(self):
        torch.manual_seed(0)
        rows = torch.as_tensor(some_rows()).float()
        rows = rows.repeat(-(-700 // len(rows)), 1)[:700]
        plain = Agent(64, 2, foresee="latents")
        plain.net.scale_to(rows)
        fast = copy.deepcopy(plain)
        quick(fast)
        self.assertEqual(list(fast.state_dict()), list(plain.state_dict()))
        for n in 700, 512, 34, 2:
            with torch.no_grad():
                a, b = (bot.net.encoder.sight(rows[:n]) for bot in (plain, fast))
            self.assertLess(float((a - b).abs().max()), 1e-4)
        self.assertEqual(counters["stats"]["unique_graphs"], 1)
        self.assertFalse(counters["graph_break"])
        for bot in plain, fast:
            bot(rows).float().logsumexp(1).sum().backward()
        for (name, a), b in zip(plain.named_parameters(), fast.parameters()):
            if a.grad is not None:
                self.assertLess(float((a.grad - b.grad).norm()), 1e-3 * float(a.grad.norm()) + 1e-6, name)
        copy.deepcopy(fast)(rows)  # still a whole bot


if __name__ == "__main__":
    unittest.main()
