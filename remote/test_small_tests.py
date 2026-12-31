"""small_tests.py on simulated shards: the rows it makes, and the whole list in small, closed in the middle and started again."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import bc_loader as L  # noqa: E402
from test_ppo_test import small_best_bot, some_rows  # noqa: E402
from test_prepare_shards import lifelike  # noqa: E402
from test_retrain import drive, write_shard  # noqa: E402

FEW = ["--device", "cpu", "--kicks", "200", "--steps", "12", "--batch", "64", "--decisions", "1000", "--matches", "8", "--length", "24", "--size", "128", "--games", "8", "--play", "30", "--trainings", "1", "--look", "4", "--onward", ".002", ".003"]
ENV = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "1"}


class SmallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.data = Path(cls.tmp.name) / "data"
        L.init_sim()
        for i in range(2):
            write_shard(cls.data, lifelike(drive(i), i), i)
        small_best_bot(cls.data.parent / "best.pt", some_rows())
        cls.command = [sys.executable, "-u", str(HERE / "small_tests.py"), "--data", str(cls.data), "--best", str(cls.data.parent / "best.pt"), *FEW]
        cls.folder = cls.data / "processed/small-tests"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_1_every_play(self):
        """All plays are the rows that the usual preparing keeps the best of, in time order."""
        from fast_rows import Tools, best_plays
        from prepare_shards import files_of

        states, _, labels, _ = files_of(self.data, 0)
        meta = L.read_meta(states)
        raw = np.frombuffer(L.decompress(states), "<f2").reshape(meta["shape"])
        y = L.read_targets(labels, len(raw), source=states.name, replays=len(meta["replays"]))
        room, luck = np.empty((2 * len(raw), 98), np.float16), np.random.default_rng(0).normal(size=2 * len(raw)).astype(np.float32)
        later = np.empty_like(room)
        (best, count), (every, _) = (best_plays(raw, meta["replays"], y, Tools(), at, lambda n: luck[:n], every=v) for v, at in ((False, room), (True, later)))
        self.assertEqual(len(every["row"]), count)
        every["inputs"] = later[every["order"]]
        key = (every["game"].astype(int) * 2 + every["player"]) * 100_000 + every["row"]
        self.assertTrue((np.diff(key) > 0).all())
        starts = np.array([r["start"] for r in meta["replays"]])[every["game"]]
        self.assertTrue(((every["row"] >= starts) & (every["row"] < starts + 200)).all())
        place = {k: i for i, k in enumerate(zip(every["row"].tolist(), every["player"].tolist()))}
        at = np.array([place[k] for k in zip(best["row"].tolist(), best["perspective"].tolist())])
        same = (every["inputs"][at] == best["inputs"]).all(1) & (every["moves"][at] == best["moves"]).all(1) & (every["odds"][at] == best["odds"]).all(1)
        self.assertGreater(same.mean(), .8)  # the others are the extra rows of flips
        self.assertGreater(len(set(at[same].tolist())), .95 * len(set(at.tolist())))
        off = np.abs(every["good"][at] - best["how_good"])
        self.assertLess(np.median(off), .05)  # the ranks depend on a sample of the rows, and a real shard has far more

    def test_2_closed_and_started_again(self):
        run, lines = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", env=ENV), []
        for line in run.stdout:
            lines.append(line)
            if ", training 1, 64x2:" in line and ", loss on unseen games" in line:  # several bots learn at once, and which one is first is luck
                break
        run.kill()
        run.stdout.close()
        run.wait()
        print("".join(lines), flush=True)
        self.assertIn("Alone on this computer", "".join(lines))
        before = {p: p.read_bytes() for p in (self.folder / "done").glob("*.json")}
        # One bot is broken: everything that doesn't need it still gets done.
        kind = next(p.stem.split("_")[1] for p in before if p.match("copy_*_0_64x2.json"))
        bot = self.folder / f"bots/{kind}-0-64x2.pt"
        whole = bot.read_bytes()
        bot.write_bytes(whole[:1000])
        out = subprocess.run(self.command, capture_output=True, text=True, encoding="utf-8", env=ENV)
        print(out.stdout[-3000:], flush=True)
        self.assertEqual(out.returncode, 1)
        self.assertRegex(out.stdout + out.stderr, f"STOPPED: \\d parts failed twice: .*ppo {kind}-0-64x2 ppo")
        self.assertIn("Traceback", out.stdout)
        self.assertNotIn("      \n      \n", out.stdout)
        self.assertIn("BC with La-JEPA against normal BC, after PPO, 128x4, training 1", out.stdout)
        bot.write_bytes(whole)
        out = subprocess.run(self.command, capture_output=True, text=True, encoding="utf-8", env=ENV)
        print(out.stdout[-6000:], flush=True)
        self.assertEqual(out.returncode, 0, out.stdout[-3000:] + out.stderr[-3000:])
        self.assertEqual({p: p.read_bytes() for p in before}, before)  # nothing is done twice
        done = {p.stem for p in (self.folder / "done").glob("*.json")}
        self.assertEqual(sum(name.startswith("match") for name in done), 2 + 3 + 4 + 2 + 2 + 2 + 3 + 4)
        self.assertEqual(sum(name.startswith("copy") for name in done), 4 + 1 + 3)
        self.assertEqual(sum(name.startswith("ppo") for name in done), 4 + 6 + 3 + 3)
        self.assertRegex(out.stdout, r"BC with La-JEPA against normal BC, after PPO, 64x2: [+-]\d")
        self.assertRegex(out.stdout, r"normal BC \+ warm-up \(critic and La-JEPA\) against normal BC \+ warm-up \(critic\), after PPO, 64x2: [+-]\d")
        self.assertRegex(out.stdout, r"best bot's critic explains.* with its own network -?\d+%.*; with a small one beside it -?\d+%")
        self.assertRegex(out.stdout, r"BC with La-JEPA \+ warm-up \(critic\) against normal BC \+ warm-up \(critic\), after PPO, 64x2: [+-]\d")
        self.assertRegex(out.stdout, r"BC with La-JEPA against normal BC, after 0.003M decisions of PPO, 64x2: [+-]\d")
        self.assertRegex(out.stdout, r"normal BC after 0.003M decisions of PPO against the same bot for all, normal BC after PPO, 64x2: [+-]\d")
        self.assertRegex(out.stdout, r"BC with high-level La-JEPA against BC with La-JEPA, after 0.003M decisions of PPO, 64x2: [+-]\d")
        far = [json.loads((self.folder / f"done/ppo_normal-0-64x2_{way}.json").read_text())["log"] for way in ("ppo", "0.002M", "0.003M")]
        self.assertEqual([r["round"] for log in far for r in log], list(range(1, 1 + sum(map(len, far)))))  # each goes on where the one before ended
        self.assertGreaterEqual(far[2][-1]["decisions"], 3000)
        prepared = json.loads((self.folder / "done/ppo_normal-0-64x2_both.json").read_text())["log"]
        self.assertEqual([r["drift"] > 0 for r in prepared[:13]], [False] * 4 + [True] * 8 + [False])
        self.assertGreater(prepared[5]["ahead"], 0)
        again = subprocess.run([*self.command, "--steps", "13"], capture_output=True, text=True, encoding="utf-8", env=ENV)
        self.assertIn("begun with other settings", again.stdout + again.stderr)

    def test_4_the_two_lists(self):
        """--dit first, closed in the middle, then the long list for a while, then --dit to its end. Neither minds the other's parts.
        In the end all matches are to use the quicker look at a row, which can't be compiled: they get done without it."""
        data = Path(self.tmp.name) / "again/data"
        shutil.copytree(self.data, data, ignore=shutil.ignore_patterns("small-tests"))
        command = [str(data) if part == str(self.data) else part for part in self.command]
        done = lambda: {p: p.read_bytes() for p in (data / "processed/small-tests/done").glob("*.json")}

        def until(finished, *more):
            """The list until a part of this kind is finished. Returns what it wrote."""
            run, lines = subprocess.Popen([*command, *more], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", env=ENV), []
            for line in run.stdout:
                lines.append(line)
                if finished in line:
                    break
            run.kill()
            run.stdout.close()
            run.wait()
            print(text := "".join(lines), flush=True)
            self.assertIn(finished, text)
            return text
        text = until("BC with diffusion La-JEPA (DiT), training 1, 64x2: ", "--dit")
        self.assertLess(text.index("BC with diffusion La-JEPA (DiT), alone: 64x2"), text.index("(DiT), training 1"))
        self.assertRegex(text, r"of the rows to learn from \d+% go on for 0.3 seconds, .* \d+% go on for 10.0 seconds")
        first = done()
        text = until("PPO after normal BC, training 1, 64x2", )
        self.assertIn("parts were done before", text)
        second = done()
        self.assertEqual({p: second[p] for p in first}, first)
        (data / "processed/small-tests/done/quick.json").write_text(json.dumps({"line": "to be used", "use": True, "ready": 0, "saves": {"copy": 0, "ppo": 0, "match": 1}}))
        second = done()
        out = subprocess.run([*command, "--dit"], capture_output=True, text=True, encoding="utf-8",
                             env={**ENV, "CXX": "no-such-compiler", "TORCHINDUCTOR_CACHE_DIR": str(data.parent / "empty")})
        print(out.stdout[-3000:], flush=True)
        self.assertEqual(out.returncode, 0, out.stdout[-3000:] + out.stderr[-3000:])
        self.assertIn("InductorError", out.stdout)  # no compiler, which Windows and Linux say in different words
        first_try, second_try = out.stdout.split("What failed once more, one at a time")
        self.assertEqual({line.split()[1] for line in first_try.splitlines() if "FAILED:" in line}, {"match"})
        self.assertNotIn("FAILED", second_try)
        last = done()
        self.assertEqual({p: last[p] for p in second}, second)
        for size in "64x2", "128x4":
            for other in "BC with La-JEPA", "normal BC", "BC with the same DiT without diffusion":
                self.assertRegex(out.stdout, rf"BC with diffusion La-JEPA \(DiT\) against {other}, after PPO, {size}: [+-]\d")
        self.assertIn("What tells whether the diffusion helps", out.stdout)

    def test_5_errors_of_crossed_matches(self):
        """Every bot plays all of the other kind: the error comes from how much the bots differ, not from the number of matches."""
        import contextlib
        import io
        from types import SimpleNamespace
        import small_tests as S
        folder = Path(self.tmp.name) / "crossed"
        (folder / "done").mkdir(parents=True)
        better, worse, parts = [1., 2., 3.], [0., .5, 1.], {}
        for a, x in enumerate(better):
            for b, y in enumerate(worse):
                parts[name := f"match dit-{a}-64x2+ppo latents-{b}-64x2+ppo 256"] = []
                (folder / "done" / f"{name.replace(' ', '_')}.json").write_text(json.dumps({"ahead": x - y}))
        args = SimpleNamespace(folder=folder, parts={"clock 64x2 128x4": [], **parts}, matches=8, length=8, onward=[1], longest=1)
        (folder / "done/clock_64x2_128x4.json").write_text(json.dumps({"sizes": {"64x2": {"seconds": {"ppo": 1}}}, "need": {}, "free": 0}))
        with contextlib.redirect_stdout(said := io.StringIO()):
            S.summary(args)
        self.assertIn("after PPO, 64x2: +1.50 (standard error 0.65)", said.getvalue())  # (1 / 3 + .25 / 3) ** .5

    def test_3_who_scores(self):
        """goals() alone says what foresee_kinds.py writes beside the kinds of situation."""
        import foresee_ppo as P
        rows = self.folder / "rows/shard_00000/train"
        copy = Path(self.tmp.name) / "copy"
        shutil.copytree(rows, copy)
        (copy / "goals.npz").unlink()
        P.save(P.new_agent(P.Games([rows], "cpu"), 0, width=64, blocks=1), Path(self.tmp.name) / "teacher.pt")
        subprocess.run([sys.executable, str(HERE / "foresee_kinds.py"), str(Path(self.tmp.name) / "teacher.pt"), str(copy), "--kinds", "4", "--device", "cpu"], check=True, env=ENV, capture_output=True)
        mine, theirs = (np.load(f / "goals.npz")["kinds"] for f in (rows, copy))
        np.testing.assert_array_equal(mine, theirs)
        self.assertEqual(sorted(np.unique(mine).tolist()), [-1, 0, 1, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
