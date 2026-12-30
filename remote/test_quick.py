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
from model.sight import Sight  # noqa: E402
from quick import everywhere  # noqa: E402
from test_ppo_test import some_rows  # noqa: E402


class Quick(unittest.TestCase):
    def test_same_bots(self):
        torch.manual_seed(0)
        rows = torch.as_tensor(some_rows()).float()
        rows = rows.repeat(-(-700 // len(rows)), 1)[:700]
        bots = [Agent(64, 2, foresee="latents"), Agent(128, 4)]
        for bot in bots:
            bot.net.scale_to(rows)
        names = [list(bot.state_dict()) for bot in bots]

        def look(bot, n):
            """What a bot of a training, of its slow copy and of play sees and learns."""
            out, half = [], torch.autocast("cpu", torch.bfloat16)
            bot.zero_grad()
            with half:
                seen = bot(rows[:n])
            seen.float().logsumexp(1).sum().backward()
            out += [seen.detach().float(), *(w.grad.clone() for w in bot.parameters() if w.grad is not None)]
            slow = copy.deepcopy(bot).eval().requires_grad_(False)
            for x in rows[:n], rows[:n].half():
                with torch.no_grad(), half:
                    out.append(slow.net.encoder.sight(x))
            with torch.inference_mode():
                out.append(slow(rows[:n]).float())
            return out

        plain = {(k, n): look(bot, n) for k, bot in enumerate(bots) for n in (700, 512, 34, 2)}
        everywhere()
        self.addCleanup(lambda: (setattr(Sight, "forward", Sight.plain), delattr(Sight, "plain")))
        everywhere()  # twice does nothing more
        for (k, n), before in plain.items():
            for a, b in zip(before, look(bots[k], n), strict=True):
                self.assertLess(float((a - b).norm()), 2e-2 * float(a.norm()) + 1e-4, (k, n))
        print(dict(counters["stats"]), dict(counters["recompile_limit"]))
        self.assertLessEqual(counters["stats"]["unique_graphs"], 6)  # PyTorch gives up after 8
        self.assertFalse(counters["graph_break"])
        self.assertEqual([list(bot.state_dict()) for bot in bots], names)


if __name__ == "__main__":
    unittest.main()
