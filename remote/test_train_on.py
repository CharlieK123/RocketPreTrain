"""Run train_on.py on a small copy of the PC: it stops after a pass, goes on, and ends in the viewer."""
import os
import re
import shutil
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

            def played(out):
                summary = out.split("=== Summary")[1].split("=== The viewer")[0].strip().splitlines()
                return [tuple(name.strip() for name in line.split(" won ")[0].split(" v ")) for line in summary]

            def run(passes, *more, code=0):
                done = subprocess.run([sys.executable, str(REPO / "remote/train_on.py"), "--device", "cpu", "--workers", "2", "--games", "4",
                                       "--shards", "1", "--steps", str(STEPS), "--passes", str(passes), *more], cwd=root, env=env, text=True,
                                      encoding="utf-8", input="q\n", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
                print(done.stdout)
                self.assertEqual(done.returncode, code)
                return done.stdout

            make_pc(root)
            inner, nexto = root / "RocketPreTrain", root / "checkpoints/nexto_exact"
            self.assertIn("needs the finished job 007", run(5, code=1))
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
            flicks = " lively with flicks and recorded kick-offs"
            alone = [(bot + how, NEXTO + how) for bot in (NEW, FORMER) for how in (" network alone at temperature 0.5", "")]
            self.assertEqual(played(out),
                             [(NEW + flicks, NEXTO + " steady"), (NEW + flicks, NEXTO + flicks), (NEW + flicks, FORMER + flicks), *alone])
            self.assertIn(f"BLUE = {NEW}{flicks}    ORANGE = {NEXTO} steady", out)
            for number, how in (1, " steady"), (2, flicks):
                self.assertRegex(out, rf" {number}  {NEW}{flicks} \(blue\) vs {NEXTO}{how} \(orange\). In 256 games blue won \d+, drew \d+, lost \d+\n")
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

            cool = " network alone at temperature 0.5"
            out = run(16, "--alone")  # trains nothing more, and no viewer. Without new shards only the matches
            self.assertNotIn("Training: ", out)
            self.assertNotIn("=== The viewer", out)
            self.assertIn("this check is left out", out)
            self.assertEqual(played(out), [(NEW + cool, NEXTO + cool), (FORMER + cool, NEXTO + cool), (NEW, NEXTO), (FORMER, NEXTO)])
            for path in (inner / "data/gc").glob("*/shard_00000.*"):  # another shard
                shutil.copy(path, path.with_name(path.name.replace("shard_00000", "shard_00012")))
            about = inner / "data/gc/labels/shard_00012.idm.json"
            about.write_text(about.read_text().replace("shard_00000", "shard_00012"))
            last = hashes(root)
            out = run(16, "--alone")
            self.assertIn("shards [0], which it learned from, and of shards [12], which it has never seen", out)
            rows = re.findall(r"^no spin on time (\d+M) rows +(\d\.\d{4}) +\d+\.\d% +(\d\.\d{4}) +\d+\.\d%$", out, re.M)
            self.assertEqual([name for name, *_ in rows], ["10M", "20M", "30M", "39M", "40M"])
            self.assertTrue(all(a == b and float(a) < 5.7 for _, a, b in rows))  # the same games under another number
            best = min(rows, key=lambda row: float(row[2]))[0]
            self.assertIn(f"Lowest loss on new games: no spin on time {best} rows", out)
            self.assertIn((f"no spin on time {best} rows{cool}", NEXTO + cool), played(out))
            look = run(16, "--new-games")
            self.assertNotIn("=== Matches", look)
            self.assertEqual(re.findall(r"Lowest loss.*rows", look), re.findall(r"Lowest loss.*rows", out))
            self.assertEqual(hashes(root), last)


if __name__ == "__main__":
    unittest.main()
