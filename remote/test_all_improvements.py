"""Run all_improvements.py on a small copy of the PC: rows, kick-offs, both networks, matches, the viewer, and a job that was stopped."""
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
from test_watch import FAKE

NEW, NEXTO, BEFORE = "all improvements 0M rows", "Nexto bot 15M rows", "no spin on time 39M rows"
COOL, FLICKS = " network alone at temperature 0.5", " lively with flicks and recorded kick-offs"


class TestLessons(unittest.TestCase):
    def test_kick_offs_take_the_place_of_the_replays(self):
        """Every row before the first touch comes from the simulator, all others stay, and the bot isn't shown its own turning."""
        import json
        import all_improvements as A
        from bc_loader import load_action_table
        from every_play import FILES, KEPT, _signature

        rng, n = np.random.default_rng(0), 3000
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "shard_00000"
            folder.mkdir()
            inputs = rng.normal(size=(n, len(KEPT))).astype(np.float16)
            inputs[:, A.HIT] = np.arange(n) >= 300
            for name, values in {"inputs": inputs, "moves": np.full((n, 12), 5, np.int16), "odds": np.full((n, 12), 1 / 12, np.float16),
                                 "plans": np.full((n, 2), 3, np.int8), "how_good": np.full(n, .8, np.float16)}.items():
                np.save(folder / f"{name}.npy", values)
            (folder / "manifest.json").write_text(json.dumps({"signature": _signature(), "rows": n}))
            plays = A.Lessons([folder], "cpu", 4000)
            batches = list(plays(0))
        self.assertEqual(sum(len(b.top1) for b in batches), n)
        x, moves, odds = (np.concatenate([v.numpy() for v in some]) for some in zip(*((np_cat(b.objects), b.topk_ids, b.soft_target_probs) for b in batches)))
        driven = x[:, A.HIT] < .5
        self.assertEqual(driven.sum(), 300)
        self.assertTrue((odds[driven, 0] == 1).all() and (odds[driven, 1:] == 0).all() and (moves[~driven] == 5).all())
        self.assertGreater((load_action_table()[moves[driven, 0], 0] > .99).mean(), .6)
        self.assertGreater((x[driven, 19] > .5).mean(), .05)  # they flip on their way
        self.assertTrue((x[driven, 6:9] == 0).all() and (x[~driven, 8] == 0).all())
        self.assertGreater(np.abs(x[~driven, 6:8]).sum(1).min(), 0)  # told of the tank at pad 3
        self.assertTrue((x[:, [57, 58, 60, 61, 62, 63]] == 0).all())
        self.assertEqual(len(FILES), 3)


def np_cat(objects):
    import torch
    return torch.cat(objects, 1)


class TestTanks(unittest.TestCase):
    def test_draw(self):
        """The bot goes as often as the odds say, keeps to a trip, and has none before the kick-off ball is hit."""
        import torch
        import tanks as T

        class Net(torch.nn.Module):
            def forward(self, x):
                odds = torch.tensor([.6, .4, 0, 0, 0, 0, 0]).clamp_min(1e-9).log()
                return odds.expand(len(x), -1)

        n = 4000
        obs, new = np.zeros((n, 234), np.float32), np.zeros(n, bool)
        obs[:, T.HIT] = 1
        tanks = T.Tanks(Net(), 0)
        first = tanks(obs, new)
        share = .4 ** 2 / (.4 ** 2 + .6 ** 2)
        self.assertEqual(set(first), {-1, T.BIG[0]})
        self.assertAlmostEqual((first >= 0).mean(), share, delta=.03)
        second = tanks(obs, new)
        self.assertGreater((first == second).mean(), .97)
        for _ in range(200):
            last = tanks(obs, new)
        self.assertAlmostEqual((last >= 0).mean(), share, delta=.03)
        self.assertLess((first == last).mean(), .8)
        obs[:, T.HIT] = 0
        self.assertTrue((tanks(obs, new) == -1).all())

    def test_mirror(self):
        """A tank on the left is one on the right in the mirror, and the bot is told the way to it there."""
        import torch
        import errand
        import tanks as T
        from bc_loader import PAD_XY, load_action_table
        from every_play import unfold
        from loader import OBJ_LENGTHS
        from model.mirror import Mirror

        rng = np.random.default_rng(0)
        row = np.zeros((6, 98), np.float32)
        row[:, :2], turn = rng.uniform(-.5, .5, (6, 2)), rng.uniform(-3, 3, 6)
        row[:, 9], row[:, 10], row[:, 14] = np.cos(turn), np.sin(turn), 1
        x, tank = unfold(torch.from_numpy(row)), torch.as_tensor(T.BIG)
        mirror = Mirror(load_action_table(), PAD_XY)
        turned = torch.cat(mirror.image(x.split(OBJ_LENGTHS, 1)), 1)
        self.assertTrue(np.allclose(PAD_XY[mirror.pad[tank], 0], -PAD_XY[tank, 0]))
        told, there = errand.tell(x, tank), errand.tell(turned, mirror.pad[tank])
        self.assertTrue(torch.allclose(there[:, 7], told[:, 7], atol=1e-3))
        self.assertTrue(torch.allclose(there[:, 6], -told[:, 6], atol=1e-3))


class TestAllImprovements(unittest.TestCase):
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
            for k in 4, 5:  # it went on after the bot that counts here
                older(inner / f"checkpoint_v4_no-spin-on-time_cccc-lead21-mean_{k}.pt", 9_701_376 * k, {"model": model.state_dict(), "average": model.state_dict()})
            taught = torch.load(nexto / "epoch_001.pt", weights_only=True)
            for k in 1, 3:
                older(nexto / f"epoch_{k:03d}.pt", 5_038_080 * k, taught)

            env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1"}
            if os.name != "nt":
                viewer = Path(tmp) / "rocket_league_BC/RocketBC"
                viewer.mkdir(parents=True)
                env["HOME"] = tmp
                (viewer / "rlviser.exe").touch()
                (viewer / "rlviser").write_text(FAKE)
                (viewer / "rlviser").chmod(0o755)
            elif not (Path.home() / "rocket_league_BC/RocketBC/rlviser.exe").is_file():
                self.skipTest("RocketBC is not here")
            command = [sys.executable, str(REPO / "remote/all_improvements.py"), "--device", "cpu", "--workers", "2", "--games", "4", "--steps", "40",
                       "--lessons", "8"]

            def run(*more, code=0):
                done = subprocess.run([*command, *more], cwd=root, env=env, text=True, encoding="utf-8", input="q\n", stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, timeout=900)
                print(done.stdout)
                self.assertEqual(done.returncode, code)
                return done.stdout

            def files():
                return {name: content for name, content in hashes(root).items() if name.suffix != ".alive"}

            before = files()
            out = run("--shards", "3", code=1)
            self.assertIn("shards [3] or their labels aren't here", out)
            self.assertEqual(files(), before)

            # The second window waits for the first, which is closed after the first quarter of the training.
            command += ["--shards", "2"]
            stopped = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            quarter, end = [inner / f"checkpoint_v4_all-improvements_2-mean_{k}.pt" for k in range(1, 5)], time.monotonic() + 600
            while not quarter[0].exists() and time.monotonic() < end and stopped.poll() is None:
                time.sleep(.05)
            stopped.kill()
            stopped.wait()
            self.assertTrue(quarter[0].exists())
            time.sleep(1)
            tanks = torch.load(next(q for q in quarter if q.exists()), weights_only=True)["tanks"]

            scores = subprocess.Popen([*command, "--scores"], cwd=root, env=env, text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = run()
            self.assertNotIn("a small network learns", out)
            self.assertNotIn("1 of 4 quarters", out)
            self.assertIn("4 of 4 quarters", out)
            self.assertRegex(out, r"loss \d\.\d+, its likeliest move is the person's \d+\.\d% of the time")
            self.assertNotIn("=== Matches", out)
            scored = scores.communicate(timeout=600)[0]
            print(scored)
            self.assertEqual(scores.returncode, 0)
            self.assertIn("The training runs in the other window", scored)
            summary = scored.split("=== Summary")[1].split("===")[0].strip().splitlines()
            self.assertEqual([tuple(name.strip() for name in line.split(" won ")[0].split(" v ")) for line in summary],
                             [(NEW + COOL, NEXTO + COOL), (NEW + FLICKS, NEXTO + FLICKS), (NEW + COOL, BEFORE + COOL)])
            self.assertIn(f"BLUE = {NEW + COOL}    ORANGE = {NEXTO + COOL}", out)
            self.assertIn(f"1  {NEW + COOL} (blue) vs {NEXTO + COOL} (orange)\n", out)
            self.assertEqual([q.exists() for q in quarter], [False, False, False, True])
            after = files()
            self.assertEqual({k: after[k] for k in before}, before)

            saved = torch.load(quarter[3], weights_only=True)
            self.assertEqual(int(saved["optimizer"]["state"][0]["step"]), 8)
            self.assertTrue(all(torch.equal(v, saved["tanks"][name]) for name, v in tanks.items()))
            self.assertIn("encoder.sight.mu", saved["average"])
            self.assertTrue(saved["optimizer"]["param_groups"][0]["matrices"])

            out = run()  # finished: only the viewer opens
            self.assertNotIn("Training: ", out)
            self.assertIn(f"BLUE = {NEW + COOL}    ORANGE = {NEXTO + COOL}", out)
            self.assertNotIn("=== Matches", run("--scores"))
            self.assertEqual(files(), after)

            check = subprocess.run([sys.executable, str(REPO / "remote/first_touch.py"), "--device", "cpu", "--shards", "2"], cwd=root, env=env, text=True,
                                   encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
            print(check.stdout)
            self.assertEqual(check.returncode, 0)
            self.assertRegex(check.stdout, r"all improvements +never seen +loss +\d+\.\d+, agreed +\d+\.\d%   loss \d+\.\d+")
            self.assertEqual(files(), after)


if __name__ == "__main__":
    unittest.main()
