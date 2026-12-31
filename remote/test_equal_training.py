"""Run equal_training.py, watch_longest.py, watch_flicks.py and kick_off_check.py on a small copy of the PC, with the viewer."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_watch import FAKE, REPO, STEPS


class TestEqualTraining(unittest.TestCase):
    def test_matches_then_viewer(self):
        done = self.run_job(range(1, 8))
        self.assertEqual(done.returncode, 0)
        summary = done.stdout.split("=== Summary")[1].split("=== The viewer")[0].strip().splitlines()
        people, nexto = "no spin on time 39M rows", "Nexto bot 35M rows"
        expected = [(people + " calm", nexto + " calm"), (people + " steady", nexto + " steady"), (people + " last early jumps", nexto + " calm")]
        expected += [(f"no spin on time {a}M rows steady", f"Nexto bot {b}M rows steady") for a, b in ((29, 30), (19, 20), (10, 10))]
        expected += [("today's V4 steady", nexto + " steady")]
        self.assertEqual([tuple(line.split(" won ")[0].split(" v ")) for line in summary], expected)
        self.assertIn(f"BLUE = {people} calm    ORANGE = {nexto} calm", done.stdout)
        self.assertRegex(done.stdout, rf"1  {people} calm \(blue\) vs {nexto} calm \(orange\). In 256 games blue won \d+, drew \d+, lost \d+\n")

    def test_viewer_opens_without_matches(self):
        done = self.run_job((1,))  # a fresh Nexto bot has no epoch with as many rows
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("The viewer opens anyway", done.stdout)
        self.assertIn("BLUE = today's V4 calm    ORANGE = today's V4", done.stdout)

    def test_watch_longest(self):
        done = self.run_job((1, 2, 3), "watch_longest.py", "2\nq\n", 2)
        self.assertEqual(done.returncode, 0)
        people, nexto = "no spin on time 39M rows", "Nexto bot 15M rows"
        self.assertLess(done.stdout.index(f"BLUE = {people} steady    ORANGE = {nexto} steady"),
                        done.stdout.index(f"BLUE = {people} calm    ORANGE = {nexto} calm"))
        self.assertIn(f"{people} steady v {nexto} steady won ", done.stdout)

    def test_watch_flicks(self):
        done = self.run_job((1, 2, 3), "watch_flicks.py", "2\n3\n4\nq\n", 4, ())
        self.assertEqual(done.returncode, 0)
        people, nexto = "no spin on time 39M rows", "Nexto bot 15M rows"
        flicks, alone, rules = " lively with flicks and recorded kick-offs", " network alone at temperature 0.5", "our rules (recorded kick-offs and the flick rule)"
        places = [done.stdout.index(f"BLUE = {a}    ORANGE = {b}\n{words}\n") for a, b, words in (
            (people + flicks, nexto + flicks, f"FAIR MATCH. Both sides: {rules}."),
            (people + alone, nexto + alone, "FAIR MATCH. Both sides: the network alone, no rules of ours."),
            (people + flicks, nexto + " steady", f"NOT A FAIR MATCH. Blue: {rules}. Orange: the steady rule only."),
            (people + flicks, people + flicks, f"FAIR MATCH. Both sides: {rules}."))]
        self.assertEqual(places, sorted(places))

    def test_kick_off_check(self):
        """Scores and counts without a viewer, so that the next job can start. With a recorded run-up no car stops and all flip."""
        done = self.run_job((1, 2, 3), "kick_off_check.py", "", 0, ("--device", "cpu", "--workers", "2", "--games", "4", "--count", "32"))
        self.assertEqual(done.returncode, 0)
        people, nexto = "no spin on time 39M rows", "Nexto bot 15M rows"
        steady, kicks, flicks = " steady", " steady and recorded kick-offs", " lively with flicks and recorded kick-offs"
        summary = done.stdout.split("=== Summary")[1].split("===")[0].strip().splitlines()
        self.assertEqual([tuple(line.split(" won ")[0].split(" v ")) for line in summary],
                         [(people + flicks, nexto + steady), (people + kicks, nexto + steady), (people + flicks, nexto + flicks)])
        table = done.stdout.split(f"\n{people + kicks}, against {nexto + steady}\n")[1].split("\n\n")[0]
        self.assertRegex(table, r"all +32 +\d+% +0% +- +100%")

    def run_job(self, epochs, script="equal_training.py", typed="q\n", watched=1, options=("--device", "cpu", "--workers", "2", "--games", "4")):
        import torch
        from bc_loader import load_action_table
        from main import Model

        def save(path, steps, table=None):
            model = Model(action_space=279 if table is None else 90)
            optimizer = torch.optim.AdamW(model.parameters())
            sum(w.sum() for w in model.parameters()).backward()
            optimizer.step()
            saved = optimizer.state_dict()
            for state in saved["state"].values():
                state["step"] = torch.tensor(float(steps))
            torch.save({"model": model.state_dict(), "optimizer": saved, **({} if table is None else {"action_table": table})}, path)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root, env = Path(tmp) / "RocketPreTrain", {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1"}
            inner, nexto = root / "RocketPreTrain", root / "checkpoints/nexto_exact"
            for folder in (inner / "data/gc/states", nexto):
                folder.mkdir(parents=True)
            (inner / "data/gc/states/shard_00000.zst").touch()
            save(inner / "checkpoint_v4_orientfix_1.pt", 18948)
            for k in range(1, 5):  # as on the PC: 9.7M rows a pass, 5M an epoch
                save(inner / f"checkpoint_v4_no-spin-on-time_cccc-lead21-mean_{k}.pt", k * 4737)
            for k in epochs:
                save(nexto / f"epoch_{k:03d}.pt", k * 2460, torch.from_numpy(load_action_table()[:90]))
            if os.name != "nt":
                viewer = Path(tmp) / "rocket_league_BC/RocketBC"
                viewer.mkdir(parents=True)
                env["HOME"] = tmp
                (viewer / "rlviser.exe").touch()
                (viewer / "rlviser").write_text(FAKE)
                (viewer / "rlviser").chmod(0o755)
            elif not (Path.home() / "rocket_league_BC/RocketBC/rlviser.exe").is_file():
                self.skipTest("RocketBC is not here")
            done = subprocess.run([sys.executable, str(REPO / "remote" / script), *options, "--steps", str(STEPS)], cwd=root, env=env, text=True, encoding="utf-8", input=typed,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        print(done.stdout)
        self.assertEqual(done.stdout.count("STOPPED"), watched)
        return done


if __name__ == "__main__":
    unittest.main()
