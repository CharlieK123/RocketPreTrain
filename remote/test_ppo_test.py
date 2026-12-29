"""python remote/test_ppo_test.py: the PPO test on a tiny copy of the best bot, stopped in the middle and started again."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np
import torch

import errand
import foresee_ppo as P
import ppo_test
from bc_loader import load_action_table
from main import Model
from many_matches import Matches
from tanks import BIG, SHARPEN


def some_rows(n=64, steps=60, seed=1):
    sim, rng, rows = Matches(n, seed, load_action_table(), match=True), np.random.default_rng(seed), []
    for _ in range(steps):
        sim.step(rng.integers(279, size=(n, 2)))
        rows.append(torch.from_numpy(sim.observe().reshape(-1, 234)))
    return torch.cat(rows)


def small_best_bot(path, rows):
    """A file like the best bot's, with 8 blocks but 64 numbers a token."""
    torch.manual_seed(0)
    model = Model(sight=True, fine=True, width=64, ffn="own").scale_to(P.hide(rows))
    torch.save({"model": model.state_dict(), "average": model.state_dict(), "tanks": errand.ErrandNet.load().state_dict(), "shards": [0, 1]}, path)


class Tanks(unittest.TestCase):
    def test_as_the_bot_was_told(self):
        """The plans that are drawn on the device are those of tanks.Tanks with the same luck, and write the same inputs."""
        import every_play
        net, rows = errand.ErrandNet.load().requires_grad_(False), some_rows()
        rows[::2, 59] = 1  # as if the kick-off ball had been hit
        plans = P.Plans(net, len(rows), "cpu", torch.Generator().manual_seed(0))
        seen = plans(rows)
        odds = net(rows).log_softmax(1).numpy()
        choice = (SHARPEN * odds + plans.luck.numpy()).argmax(1)
        tank = np.where((choice > 0) & (rows[:, 59].numpy() > .5), BIG[choice - 1], -1)
        torch.testing.assert_close(seen, every_play.tell(rows, torch.from_numpy(tank), torch.full((len(rows),), -1), air=False))
        self.assertGreater((tank >= 0).sum(), 3)
        self.assertGreater((tank < 0).sum(), 3)
        some = torch.arange(100, 200)
        torch.testing.assert_close(plans(rows[some], cars=some), seen[some])

    def test_luck_lasts(self):
        """It's drawn anew for 1 car in 45 and at kick-offs."""
        x = some_rows()
        x = x[x[:, errand.BOOST] < .97]
        plans = P.Plans(errand.ErrandNet.load().requires_grad_(False), len(x), "cpu", torch.Generator().manual_seed(0))
        before, new = plans.luck, torch.arange(len(x)) < 1000
        plans(x, new)
        changed = (plans.luck != before).any(1)
        self.assertTrue(changed[:1000].all())
        self.assertAlmostEqual(float(changed[1000:].float().mean()), 1 / 45, delta=.008)


class Job(unittest.TestCase):
    def test_stopped_and_started_again(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            home = Path(tmp)
            small_best_bot(home / "start.pt", some_rows())
            command = [sys.executable, "-u", str(HERE / "ppo_test.py"), "--start", str(home / "start.pt"), "--device", "cpu", "--minutes", "0.2", "--turn", "0.05", "--check", "0.1",
                       "--matches", "16", "--length", "24", "--size", "256", "--games", "8", "--steps", "40", "--critic-first", "2", "--prepare", "1"]
            env = {**os.environ, "PYTHONUTF8": "1"}
            run = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", env=env)
            lines = []
            for line in run.stdout:
                lines.append(line)
                if "after 0.1 minutes" in line:  # trained, and none of the matches is played yet
                    break
            run.kill()
            run.stdout.close()
            run.wait()
            self.assertTrue(any("after 0.1 minutes" in line for line in lines), "".join(lines))
            folder = home / "ppo-test-0"
            (folder / "matches.json").unlink(missing_ok=True)
            done = {name: torch.load(folder / f"{name}.pt", weights_only=True)["ppo"]["done"] for name in ("normal", "critic", "latents")}
            self.assertGreater(min(done.values()), 0)
            out = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=env)
            self.assertEqual(out.returncode, 0, out.stdout[-3000:] + out.stderr[-3000:])
            now = json.loads((folder / "matches.json").read_text())
            self.assertEqual(sorted((v["minute"], *v["names"]) for v in now.values()),
                             sorted((m, a, b) for m in (.1, .2) for a, b in (("normal", "best bot"), ("critic", "best bot"), ("latents", "best bot"), ("critic", "normal"), ("latents", "normal"), ("latents", "critic"))))
            for name in done:
                state = torch.load(folder / f"{name}.pt", weights_only=True)
                self.assertGreater(state["ppo"]["done"], done[name])
                self.assertAlmostEqual(sum(state["ppo"]["spent"].values()) / 60, .2, delta=.1)
            # What it leaves is a file that every match and viewer can open.
            import compare_bots
            first = torch.load(home / "start.pt", weights_only=True)["average"]
            for name in done:
                bot = compare_bots.Bot(home / f"checkpoint_ppo-test-0-{name}_0.2.pt", "cpu")
                self.assertEqual(bot.act(np.zeros((3, 234), np.float32)).shape, (3, 8))
                self.assertFalse(all(torch.equal(v, first[k]) for k, v in bot.model.state_dict().items()))
            # Started once more it plays nothing again and leaves the bots as they are.
            bots = {path: path.read_bytes() for path in home.glob("checkpoint_*")}
            out = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=env)
            self.assertEqual(out.returncode, 0, out.stdout[-3000:] + out.stderr[-3000:])
            self.assertEqual(json.loads((folder / "matches.json").read_text()), now)
            self.assertEqual({path: path.read_bytes() for path in home.glob("checkpoint_*")}, bots)
            self.assertEqual(len(bots), 3)
            again = subprocess.run([*command, "--length", "32"], capture_output=True, text=True, encoding="utf-8", env=env)
            self.assertIn("begun with other settings", again.stdout + again.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
