"""Run same_training.py end to end on a small simulated copy of the PC, on the CPU."""
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from test_clean_shards import make_pc
from test_more_shards import collect_nexto, finish_first_job
from test_retrain import REPO, hashes

ROWS = 4096  # that each bot of the test learns from


class TestSameTraining(unittest.TestCase):
    def test_mixes(self):
        """Every idea is on in half of the mixes, also next to every other idea, so 16 bots tell what each one wins."""
        import same_training as S
        rng, true = np.random.default_rng(0), dict(zip(S.IDEAS, (1, -.5, .2, 0, 2, -1, .7, .4)))
        for both in ([S.mixes(0)], [S.mixes(1)], [S.mixes(0), S.mixes(1)]):
            every = [(mix, r) for r, mixes in enumerate(both) for mix in mixes]
            self.assertEqual(len({mix for mix, _ in every}), len(every))
            for a, b in itertools.product(S.IDEAS, repeat=2):
                self.assertEqual(sum(a in mix and b in mix for mix, _ in every), len(every) // (2 if a == b else 4))
            wins = S.worth({key: 3 + sum(true[idea] for idea in key[0]) + rng.normal() * .01 for key in every})
            for idea, (win, error) in wins.items():
                self.assertAlmostEqual(win, true[idea], delta=.03)
                self.assertLess(error, .02)

    def test_learning_rate(self):
        import same_training as S
        rows = np.linspace(0, 1e6, 1001)
        rates = [S.falling(1e6)(n) for n in rows]
        self.assertAlmostEqual(np.mean(rates), 1, delta=.06)
        self.assertTrue(rates[0] < .1 and max(rates) < 2 and rates[-1] < 1e-6)

    def test_hidden_turning(self):
        """Without "air" the network never sees the bot turn in the air, and only with "wheels" how it turns to the side on them."""
        import torch
        import clean_shards as C
        from every_play import tell

        class Net(torch.nn.Module):
            def forward(self, *x):
                return x[0]
        own = torch.rand(6, 26) + .1
        own[:, 16] = torch.tensor([0., 1, 0, 1, 1, 0])
        up = own[:, 16] < .5
        seen = C.hide_spin(Net(), only_in_the_air=True)(own)
        self.assertTrue((seen[up][:, C.SPIN] == 0).all() and torch.equal(seen[~up], own[~up]))
        self.assertTrue((C.hide_spin(Net())(own)[:, C.SPIN] == 0).all())
        self.assertTrue(np.array_equal(np.delete(seen, C.SPIN, 1), np.delete(own, C.SPIN, 1)))
        x = torch.cat([own, torch.rand(6, 208)], 1)
        for yaw in False, True:
            told = tell(x, torch.full((6,), -1), torch.full((6,), -1), yaw=yaw)
            self.assertTrue(torch.equal(told[up][:, C.SPIN], x[up][:, C.SPIN]) and (told[~up][:, 6:8] == 0).all())
            self.assertTrue(torch.equal(told[~up][:, 8], x[~up][:, 8] * yaw))

    def test_style(self):
        """A car rolls into the ball while it picks up a full tank and begins a flip. The next moment nothing happens."""
        import style
        from model.observation import Ball, Car, ObservationBuilder

        def row(y, speed, boost, ball, ball_speed, flipping, other=3000):
            ahead, right, up = np.eye(3)[[1, 0, 2]] * [[1], [-1], [1]]
            cars = [Car(np.array([0, at, 17.]), np.array([0, v, 0.]), np.zeros(3), ahead, right, up, np.array([fuel]),
                        np.array([1, 0, 0, flip]), np.zeros(1), np.zeros(1)) for at, v, fuel, flip in ((y, speed, boost, flipping), (other, 0, .5, 0))]
            seen = ObservationBuilder().build_obs(*cars, Ball(np.array([0, ball, 93.]), np.array([0, ball_speed, 0.]), np.zeros(3)),
                                                  np.array([200, 0, 1, 0, 0, 0, 0]), np.zeros(34))
            return np.concatenate(seen)
        before, hit, after = row(-500, 1000, .3, -300, 0, 0), row(-430, 900, 1, -200, 2000, 1), row(-370, 900, .97, -100, 2000, 1, -50)
        did = dict(zip((name.strip() for name, *_ in style.NUMBERS), style.tally(np.stack([before, hit]), np.stack([hit, after])).round(2).T))
        for name, now, later in (("ball touches per minute", 1, 0), ("with the other car close by", 0, 0), ("shots on goal per minute", 1, 0),
                                 ("speed when touching the ball", 900, 0), ("speed the ball gains towards the goal", 2000, 0),
                                 ("flips per minute", 1, 0), ("full boost tanks per minute", 1, 0), ("small boost pads per minute", 0, 0),
                                 ("boost used per minute", 0, 3), ("time behind the ball", 1, 1), ("time nearer to the ball than the other", 1, 0),
                                 ("time within 250 units of the ball", 1, 0), ("distance to the ball", 242.23, 280.49), ("speed", 900, 900),
                                 ("time with wheels down", 1, 1), ("time driving on walls", 0, 0), ("time at top speed", 0, 0)):
            np.testing.assert_allclose(did[name], [now, later], atol=.1, err_msg=name)

        # The same through a match: the first row after a kick-off or without a car has none before it.
        watch, seen = style.Watch(), np.stack([before, hit, after])[:, None, None].repeat(2, 1).repeat(2, 2)
        for obs, there in zip(seen, ([[0, 1], [1, 1]], [[1, 1], [1, 1]], [[1, 1], [1, 0]])):
            watch(obs.astype(np.float32), np.array(there, bool))
        self.assertEqual(watch.sums[1].tolist(), [3, 3])
        self.assertEqual(watch.sums[0][:, 0].tolist(), [1, 2])
        touches = style.numbers(*watch.sums)[:, 0]
        np.testing.assert_allclose(touches, [300, 600])
        with mock.patch.object(style, "LEAST", 2):
            people = style.of_people(np.stack([before, hit, after] * 2), np.array([5, 6, 7, 7, 8, 9]), np.array([0, 0, 0, 1, 1, 1]))
        self.assertEqual((people["players"], people["mean"][0]), (2, 450))
        some = {"mean": [0.] * 20, "spread": [1.] * 20, "low": [0.] * 20, "high": [1.] * 20, "unlike": .8}
        self.assertEqual(style.unlike(np.ones(20), some), 1)
        self.assertIn("2.0*", style.table({"bot": np.full(20, 2.)}, some))
        self.assertEqual({len(style.PEOPLE[k]) for k in ("mean", "spread", "low", "high")}, {len(style.NUMBERS)})

    def test_in_turn(self):
        """A job that fails doesn't keep the next one from running."""
        def run(*jobs, **env):
            r = subprocess.run([sys.executable, str(REPO / "remote/in_turn.py"), *jobs], text=True, encoding="utf-8", stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1", **env})
            return r.returncode, r.stdout
        good, bad = "remote/same_training.py --help", "remote/more_shards.py --shards many"
        code, out = run(bad, good)
        self.assertEqual(code, 1)
        self.assertLess(out.index("invalid int value"), out.index("--rounds"))
        self.assertIn(f"Failed: {bad}\n", out)
        self.assertEqual(run(good)[0], 0)
        self.assertIn("invalid choice: 'as it was'", run("remote/side_by_side.py --networks '1 + 3' EiT-4 --ways 'as it is' 'as it was'")[1])

        with tempfile.TemporaryDirectory() as tmp:  # one that fails late is started again, one that fails at once isn't
            job = Path(tmp) / "job.py"
            for seconds, tries, end in ("0", 3, 0), ("600", 1, 1):
                job.write_text("import sys\nfrom pathlib import Path\nf = Path(__file__).with_suffix('.txt')\n"
                               "n = len(f.read_text()) if f.exists() else 0\nf.write_text('x' * (n + 1))\nsys.exit(3 * (n < 2))\n")
                job.with_suffix(".txt").unlink(missing_ok=True)
                code, out = run(str(job), CLAUDE_AGAIN_SECONDS=seconds)
                self.assertEqual((code, len(job.with_suffix(".txt").read_text())), (end, tries))
                self.assertEqual(out.count("It goes on from where it was"), tries - 1)

    def run_job(self, root, *args, code=0):
        small = f"--ten 1 --plans .002 --rows {ROWS} --games 64 --steps 6 --workers 2 --reserve -6 --device cpu".split()
        r = subprocess.run([sys.executable, str(REPO / "remote/same_training.py"), *small, *args], cwd=root, text=True, encoding="utf-8",
                           env={**os.environ, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=1500)
        print(r.stdout)
        self.assertEqual(r.returncode, code)
        return r.stdout

    def test_whole_job(self):
        import torch
        import every_play
        import same_training as S
        import style
        import touch
        from bc_loader import load_action_table
        from every_play import Plays
        from main import Model

        def save(path, steps, **more):
            model = Model(action_space=90 if more else 279)
            optimizer = torch.optim.AdamW(model.parameters())
            sum(w.sum() for w in model.parameters()).backward()
            optimizer.step()
            saved = optimizer.state_dict()
            for state in saved["state"].values():
                state["step"] = torch.tensor(float(steps))
            torch.save({"model": model.state_dict(), "optimizer": saved, **more}, path)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "RocketPreTrain"
            make_pc(root)
            inner = root / "RocketPreTrain"
            data, nexto = inner / "data", root / "checkpoints/nexto_exact"
            self.assertIn("needs the finished job 007", self.run_job(root, code=1))
            full, _ = finish_first_job(data)
            for k in 1, 2, 4:  # as on the PC: 9.7M rows a pass, 5M an epoch
                save(inner / f"checkpoint_v4_no-spin-on-time_cccc-lead21-mean_{k}.pt", k * 4737)
            for k in 1, 2, 3:
                save(nexto / f"epoch_{k:03d}.pt", k * 2460, action_table=torch.from_numpy(load_action_table()[:90]))
            collect_nexto(root / "data", full)
            before = hashes(root)
            self.assertIn("hardly show any full tanks", self.run_job(root, "--plans", ".9", code=1))
            self.assertIn("GB of the disk are free", self.run_job(root, "--reserve", "1e6", code=1))
            self.assertEqual(hashes(root), before)

            out = self.run_job(root, "--rounds", "2", "--hours", "0")
            self.assertIn(f'Every bot learns from {ROWS:,} rows, as "Nexto bot 15M rows" did. The closest bot of job 007 is "no spin on time 19M rows"', out)
            self.assertIn("0 hours are over, no more mixes", out)
            mixes = ["+".join(idea.replace(" ", "-") for idea in mix) or "nothing" for mix in S.mixes(0)]
            after = hashes(root)
            self.assertEqual({k: after[k] for k in before}, before)
            added = after.keys() - before.keys()
            self.assertEqual({p.parts[3] for p in added if "processed" in p.parts}, {"every-play-v2-lead1"})
            self.assertEqual(out.count("how unlike the average person"), 32 + 11)
            bots = [p.name for p in added if "processed" not in p.parts and p.suffix == ".pt"]
            book = json.loads((inner / f"same_training_{ROWS}-lead1.json").read_text())
            self.assertEqual(len(book), 32 + 11)
            best = re.search("best mix 1: (.*) steady v", out)[1].split(", ")
            for name in [f"mix_{mix}_{ROWS}-lead1-seed67" for mix in mixes] + [
                    f"mix_{'+'.join(idea.replace(' ', '-') for idea in best)}_{ROWS}-lead1-seed{seed}" for seed in (167, 168)]:
                self.assertIn(f"checkpoint_v4_{name}_1.pt", bots)
            self.assertEqual((len(bots), sum("_nexto_" in name for name in bots)), (19, 1))

            # 32 matches of the mixes, a line for each idea, then the matches of the last bots
            summary, last = out.split("=== Summary, 16 mixes")[1].split("=== Summary, the last bots")
            self.assertEqual(summary.split("What each idea changes")[0].count(" (SE "), 32)
            number = r"[+-]\d+\.\d\d"
            wins = re.findall(rf"  (.+?) +{number} \(SE \d+\.\d\d\)   \({number}, {number}\)   {number} \(SE \d+\.\d\d\)",
                              summary.split("What each idea changes")[1])
            self.assertEqual(sorted(wins), sorted(S.IDEAS))
            pairs = [tuple(line.split(" won ")[0].split(" v ")) for line in last.splitlines() if " (SE " in line]
            one, two = (f"best mix {n}: {', '.join(best)}" for n in (1, 2))
            kicks, rival, again = " steady and recorded kick-offs", "Nexto bot 15M rows", "Nexto bot trained the same way"
            self.assertEqual({(a.strip(), b.strip()) for a, b in pairs}, {
                *((bot + how, other + how) for bot in (one, two) for other in (rival, again) for how in (" steady", kicks)),
                *((bot + " steady", "no spin on time 19M rows steady") for bot in (one, two)), (again + " steady", rival + " steady")})

            # A pass shows the plays near the ball three times, the others once. One plan can be told without the other.
            folder = [data / "processed/every-play-v2-lead1/gc/shard_00000"]

            def rows(near, plans):
                return np.concatenate([np.concatenate(b.objects, 1) for b in Plays(folder, True, plans, device="cpu", near=near)(0)])

            def far(x):
                return np.linalg.norm(x[:, 48:51], axis=1) * 5120
            every = rows(1, (True, False))
            limit = np.median(far(every)) + .1  # the ball is never within 1,000 units in this small shard
            with mock.patch.object(every_play, "NEAR", limit):
                near = rows(3, (False, True))
            close = [far(x) < limit for x in (every, near)]
            self.assertAlmostEqual(close[1].sum(), 3 * close[0].sum(), delta=5)
            self.assertAlmostEqual((~close[1]).sum(), (~close[0]).sum(), delta=5)
            self.assertTrue((every[every[:, 16] > .5][:, 6:8] != 0).any() and not every[:, touch.INPUTS].any())
            self.assertTrue(near[:, touch.INPUTS].any() and not near[near[:, 16] > .5][:, 6:8].any())

            # Running it again reuses the finished bots and matches and says the same.
            again = self.run_job(root, "--rounds", "1")
            self.assertNotIn("=== Training", again)
            self.assertNotIn("=== Matches", again)
            self.assertEqual(again.split("in all\n")[1], out.split("in all\n")[1])
            self.assertEqual(hashes(root), after)


if __name__ == "__main__":
    unittest.main()
