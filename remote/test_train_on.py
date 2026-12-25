"""Run train_on.py on a small copy of the PC: it stops after a pass, goes on, and ends in the viewer. Then kick_off_check.py."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_clean_shards import make_pc
from test_more_shards import finish_first_job
from test_retrain import REPO, hashes
from test_watch import FAKE, STEPS

NEXTO, FORMER, NEW = "Nexto bot 15M rows", "no spin on time 39M rows", "no spin on time 40M rows"
KICKS = " steady and recorded kick-offs"


class TestTrainOn(unittest.TestCase):
    def test_go_on(self):
        """A training that is stopped and goes on ends like one that isn't."""
        import torch
        from types import SimpleNamespace
        from model.train import Optimise

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(3, 5))

            def forward(self, x):
                return x @ self.w

        def batches(epoch):
            draw = torch.Generator().manual_seed(epoch)
            for _ in range(20):
                ids = torch.randint(5, (8, 1), generator=draw)
                yield SimpleNamespace(objects=(torch.randn(8, 3, generator=draw),), top1=ids[:, 0], topk_ids=ids, soft_target_probs=torch.ones(8, 1))

        with tempfile.TemporaryDirectory() as tmp:
            Optimise(3, 8, batches, Net(), "cpu", checkpoint_prefix=f"{tmp}/whole", average=.1)
            Optimise(1, 8, batches, Net(), "cpu", checkpoint_prefix=f"{tmp}/parts", average=.1)
            Optimise(3, 8, batches, Net(), "cpu", checkpoint_prefix=f"{tmp}/parts", average=.1, go_on=f"{tmp}/parts_1.pt")
            for k in 1, 2, 3:
                whole, parts = (torch.load(f"{tmp}/{name}_{k}.pt", weights_only=True) for name in ("whole", "parts"))
                self.assertEqual((whole["epoch"], parts["epoch"]), (k, k))
                self.assertEqual(parts["optimizer"]["state"][0]["step"], 20 * k)
                for kind in "model", "average":
                    self.assertTrue(torch.equal(whole[kind]["w"], parts[kind]["w"]))
                self.assertFalse(torch.equal(parts["model"]["w"], parts["average"]["w"]))

    def test_whole_job(self):
        import torch
        import clean_shards as C
        from bc_loader import load_action_table
        from main import Model
        from model.train import Optimise

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root, env = Path(tmp) / "RocketPreTrain", {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1"}
            if os.name != "nt":
                viewer = Path(tmp) / "rocket_league_BC/RocketBC"
                viewer.mkdir(parents=True)
                env["HOME"] = tmp
                (viewer / "rlviser.exe").touch()
                (viewer / "rlviser").write_text(FAKE)
                (viewer / "rlviser").chmod(0o755)
            elif not (Path.home() / "rocket_league_BC/RocketBC/rlviser.exe").is_file():
                self.skipTest("RocketBC is not here")

            def start(script, *args, code=0):
                done = subprocess.run([sys.executable, str(REPO / "remote" / script), "--device", "cpu", "--workers", "2", "--games", "4",
                                       "--steps", str(STEPS), *args], cwd=root, env=env, text=True, encoding="utf-8", input="q\n",
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
                print(done.stdout)
                self.assertEqual(done.returncode, code)
                return done.stdout

            def run(passes, code=0):
                return start("train_on.py", "--shards", "1", "--passes", str(passes), code=code)

            def played(out):
                """The matches in the summary, as pairs."""
                lines = out.split("=== Summary")[1].split("=== The viewer")[0].strip().splitlines()
                return [tuple(name.strip() for name in line.split(" won ")[0].split(" v ")) for line in lines]

            make_pc(root)
            inner, nexto = root / "RocketPreTrain", root / "checkpoints/nexto_exact"
            self.assertIn("needs the finished job 007", run(5, 1))
            _, plays = finish_first_job(inner / "data")
            prefix = inner / "checkpoint_v4_no-spin-on-time_cccc-lead21-mean"
            Path(f"{prefix}_4.pt").unlink()

            def seen(path, rows, **more):
                """Let a checkpoint say that it was trained on so many rows."""
                saved = torch.load(path, weights_only=True)
                for state in saved["optimizer"]["state"].values():
                    state["step"] = torch.tensor(float(rows // 2048))
                torch.save({**saved, **more}, path)
            Optimise(4, 2048, [plays], C.hide_spin(Model()), "cpu", checkpoint_prefix=str(prefix), label_version="v4", average=C.AVERAGE)
            for k in range(1, 5):
                seen(f"{prefix}_{k}.pt", 39_499_776 * k // 4)  # one step less than what is called 40M
            (nexto / "epoch_001.pt").unlink()
            Optimise(1, 2048, [plays], Model(), "cpu", checkpoint_prefix=str(nexto / "x"))
            weights = Model(action_space=90)
            for k in 1, 2, 3:
                saved = torch.load(nexto / "x_1.pt", weights_only=True)
                torch.save({**saved, "model": weights.state_dict(), "action_table": torch.from_numpy(load_action_table()[:90])}, nexto / f"epoch_{k:03d}.pt")
                seen(nexto / f"epoch_{k:03d}.pt", 5_038_080 * k)
            (nexto / "x_1.pt").unlink()

            before = hashes(root)
            out = run(5)
            self.assertIn("It has made 4 of 5 passes", out)
            self.assertIn("Training: passes 5 to 5", out)
            self.assertEqual(played(out), [(NEW + " calm", NEXTO + " calm"), (NEW + " steady", NEXTO + " steady"), (NEW + " steady", FORMER + " steady")])
            self.assertIn(f"BLUE = {NEW} calm    ORANGE = {NEXTO} calm", out)
            for number, how in (1, "calm"), (2, "steady"):
                self.assertRegex(out, rf" {number}  {NEW} {how} \(blue\) vs {NEXTO} {how} \(orange\). In 256 games blue won \d+, drew \d+, lost \d+\n")
            after = hashes(root)
            self.assertEqual({k: after[k] for k in before}, before)
            self.assertEqual([p.name for p in after.keys() - before.keys()], [f"{prefix.name}_5.pt"])

            out = run(6)  # as after a stop: only the pass that is missing
            self.assertIn("It has made 5 of 6 passes", out)
            self.assertIn("Training: passes 6 to 6", out)
            self.assertNotIn("Epoch 5 |", out)
            last = hashes(root)
            self.assertEqual({k: last[k] for k in after}, after)
            steps = [int(torch.load(f"{prefix}_{k}.pt", weights_only=True)["optimizer"]["state"][0]["step"]) for k in (4, 5, 6)]
            self.assertEqual(steps[2] - steps[1], steps[1] - steps[0])

            out = start("kick_off_check.py", "--count", "32")
            for a, b in (NEW + " steady", NEXTO + " steady"), (NEW + KICKS, NEXTO + " steady"), (NEXTO + " steady", NEW + KICKS):
                table = out.split(f"\n{a}, against {b}\n")[1].splitlines()[1:]
                rows = [line.split("%")[0].split()[-2] for line in table[:next(i for i, line in enumerate(table) if "all" in line) + 1]]
                self.assertEqual(int(rows[-1]), 32)
                self.assertEqual(sum(map(int, rows[:-1])), 32)
                if KICKS in a:
                    self.assertRegex(table[len(rows) - 1], r"all +32 +\d+% +0% +- +100%")  # it never stops and always flips
            lively = " lively and recorded kick-offs"
            self.assertEqual(played(out), [(NEW + lively, NEXTO + lively), (NEW + KICKS, NEXTO + KICKS), (NEW + KICKS, NEXTO + " steady"),
                                           (NEW + lively, NEW + KICKS)])
            self.assertIn(f"BLUE = {NEW}{lively}    ORANGE = {NEXTO}{lively}", out)
            self.assertEqual(hashes(root), last)


if __name__ == "__main__":
    unittest.main()
