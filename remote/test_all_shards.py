"""Run all_shards.py on a small copy of the PC: rows, both bots, the better one goes on, and so does a job that was stopped."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from test_clean_shards import make_late, make_pc
from test_retrain import REPO, drive, hashes, write_shard

PLAIN, TOLD, NEXTO, BEFORE = "all shards no plan", "all shards both plans", "Nexto bot 15M rows", "no spin on time 39M rows"
COOL, FLICKS = " network alone at temperature 0.5", " lively with flicks and recorded kick-offs"


class TestAllShards(unittest.TestCase):
    def test_pieces(self):
        """The pieces of a pass show every play once, and the next pass has another order."""
        import every_play as E

        with tempfile.TemporaryDirectory() as tmp:
            for i in range(3):
                folder, rows = Path(tmp) / f"shard_{i:05d}", 500
                folder.mkdir()
                np.save(folder / "inputs.npy", np.random.default_rng(i).normal(size=(rows, len(E.KEPT))).astype(np.float16))
                np.save(folder / "moves.npy", np.full((rows, E.TOP), i * rows + np.arange(rows)[:, None], np.int16))
                np.save(folder / "odds.npy", np.full((rows, E.TOP), 1 / E.TOP, np.float16))
                np.save(folder / "plans.npy", np.full((rows, 2), -1, np.int8))
                np.save(folder / "how_good.npy", np.full(rows, .75, np.float16))
                (folder / "manifest.json").write_text(json.dumps({"signature": E._signature(), "rows": rows}))
            folders = sorted(Path(tmp).iterdir())
            pieces = E.Plays(folders, best=True, device="cpu", pieces=3)
            self.assertEqual(pieces.rows, 1500)
            passes = [[np.concatenate([b.top1 for b in pieces(epoch)]) for epoch in range(k, k + 3)] for k in (0, 3)]
            for one in passes:
                self.assertTrue(np.array_equal(np.sort(np.concatenate(one)), np.arange(1500)))
            self.assertFalse(np.array_equal(*map(np.concatenate, passes)))
            whole = E.Plays(folders, best=True, device="cpu")
            self.assertTrue(np.array_equal(np.sort(np.concatenate([b.top1 for b in whole(1)])), np.arange(1500)))

    def test_whole_job(self):
        import torch
        from main import Model

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "RocketPreTrain"
            make_pc(root)
            inner, nexto = root / "RocketPreTrain", root / "checkpoints/nexto_exact"
            for i in 1, 2:
                write_shard(inner / "data", make_late(drive(i)), i)
            model = Model()
            fresh = torch.optim.AdamW(model.parameters())
            for w in model.parameters():
                w.grad = torch.zeros_like(w)
            fresh.step()

            def older(path, rows, like):
                """A bot that says it was trained on so many rows."""
                saved = {**like, "optimizer": fresh.state_dict()}
                for state in saved["optimizer"]["state"].values():
                    state["step"] = torch.tensor(float(rows // 2048))
                torch.save(saved, path)
            older(inner / "checkpoint_v4_no-spin-on-time_cccc-lead21-mean_4.pt", 38_805_504, {"model": model.state_dict(), "average": model.state_dict()})
            taught = torch.load(nexto / "epoch_001.pt", weights_only=True)
            for k in 1, 3:
                older(nexto / f"epoch_{k:03d}.pt", 5_038_080 * k, taught)

            command = [sys.executable, str(REPO / "remote/all_shards.py"), "--device", "cpu", "--workers", "2", "--games", "4",
                       "--steps", "40", "--pieces", "2", "--fewest", "3"]
            env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1"}

            def run(*more, code=0):
                done = subprocess.run([*command, *more], cwd=root, env=env, text=True, encoding="utf-8", stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, timeout=900)
                print(done.stdout)
                self.assertEqual(done.returncode, code)
                return done.stdout

            def played(out):
                """The matches in the summary, as pairs."""
                return [tuple(name.strip() for name in line.split(" won ")[0].split(" v ")) for line in out.split("=== Summary")[1].strip().splitlines()]

            before = hashes(root)
            out = run("--fewest", "4", code=1)
            self.assertIn("only 3 shards are ready, and it needs 4", out)
            self.assertFalse(list(inner.glob("all_shards*")) + list(inner.glob("checkpoint_v4_all*")))

            out = run("--passes", "1")
            self.assertIn("3 shards with labels are here, 0 of them still have to be prepared", out)
            self.assertIn("2 shards, ", out)
            for kind in PLAIN, TOLD:
                self.assertIn(f"Training: {kind}, up to 1 of 1 passes", out)
                self.assertRegex(out, rf"{kind}: 0\.5 passes, .* loss \d\.\d+, its likeliest move is the person's \d+\.\d% of the time")
            kind = out.split('So "')[1].split('" goes on')[0]
            self.assertIn(kind, (PLAIN, TOLD))
            one = kind + " 1 pass"
            first = [(TOLD + " 1 pass" + COOL, PLAIN + " 1 pass" + COOL), (PLAIN + " 1 pass" + COOL, NEXTO + COOL), (TOLD + " 1 pass" + COOL, NEXTO + COOL)]
            last = [(BEFORE, COOL), (BEFORE, FLICKS), (NEXTO, FLICKS), (NEXTO, "")]
            self.assertEqual(sorted(played(out)), sorted([*first, *((one + how, other + how) for other, how in last)]))

            def trained():
                return sorted(p.name.removeprefix("checkpoint_v4_all-shards-") for p in inner.glob("checkpoint_v4_all*"))
            self.assertEqual(trained(), ["both-plans_2-lead1-mean_2.pt", "no-plan_2-lead1-mean_2.pt"])
            after = hashes(root)
            self.assertEqual({k: after[k] for k in before}, before)

            # The window is closed after the first piece of the second pass.
            name = kind.removeprefix("all shards ").replace(" ", "-") + "_2-lead1-mean_"
            stopped = subprocess.Popen([*command, "--passes", "2"], cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            piece, end = inner / f"checkpoint_v4_all-shards-{name}3.pt", time.monotonic() + 300
            while not piece.exists() and time.monotonic() < end and stopped.poll() is None:
                time.sleep(.05)
            stopped.kill()
            stopped.wait()
            self.assertTrue(piece.exists())
            out = run("--passes", "2")
            self.assertNotIn(": 1.5 passes", out)
            self.assertIn(f"{kind}: 2 passes", out)
            self.assertEqual(trained(), sorted(["both-plans_2-lead1-mean_2.pt", "no-plan_2-lead1-mean_2.pt", name + "4.pt"]))
            two = kind + " 2 passes"
            self.assertEqual(sorted(played(out)), sorted([*first, (two + COOL, NEXTO + COOL), (two + COOL, one + COOL), (two + FLICKS, one + FLICKS),
                                                          *((two + how, other + how) for other, how in last)]))
            steps = [int(torch.load(inner / f"checkpoint_v4_all-shards-{name}{k}.pt", weights_only=True)["optimizer"]["state"][0]["step"]) for k in (2, 4)]
            self.assertEqual(steps[1], 2 * steps[0])

            files = hashes(root)
            out = run("--passes", "2")  # finished: nothing is trained or played again
            self.assertNotIn("Training: ", out)
            self.assertNotIn("=== Matches", out)
            self.assertEqual(hashes(root), files)


if __name__ == "__main__":
    unittest.main()
