"""Run all_improvements.py on a small copy of the PC: rows, kick-offs, both networks, matches, the viewer, and a job that was stopped."""
import contextlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from plain_nexto import answers
from test_clean_shards import make_late, make_pc
from test_retrain import REPO, drive, hashes, write_shard
from test_watch import FAKE

NEW, NEXTO, BEFORE = "all improvements 0M rows", "Nexto bot 15M rows", "no spin on time 39M rows"
COOL, FLICKS = " network alone at temperature 0.5", " lively with flicks and recorded kick-offs"
BOTH = " network alone with both views at temperature 0.5"
NO_COMPILER = """
import sys
sys.path.insert(0, %r)
import torch
import all_improvements as A

def broken(*_, **__):
    raise RuntimeError("no compiler here")

A.compiled, torch.compile = lambda args: "reduce-overhead", broken
A.main()
""" % str(REPO / "remote")
GROWS = """
import itertools, sys
sys.path.insert(0, %r)
import torch
import all_improvements as A

taken = itertools.count(20, 4)
A.compiled, A.in_use, torch.compile = lambda args: "default", lambda: next(taken) / 10, lambda model, **_: model
A.main()
""" % str(REPO / "remote")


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


    def test_quarters_share_a_pass(self):
        """Four quarters show every play about once, in place of a quarter of the plays drawn anew each time."""
        import all_improvements as A
        from every_play import MIXED

        parts = 4 * 4 * MIXED * 8  # as many as a night has pools to read, a play each

        class Pass:
            def __call__(self, epoch, begin=0):
                order, size = np.random.default_rng(epoch).permutation(parts), 4 * MIXED
                for k in range(round(begin * parts / size) * size, parts, size):
                    yield order[k:k + size]

        size = parts // (4 * MIXED) // 4
        quarters = A.lessons(Pass(), size, 4)
        for turn in range(2):
            shown = np.concatenate([part for q in range(4) for part in quarters(4 * turn + q)])
            self.assertEqual(sorted(shown), list(range(parts)))
        alone = A.lessons(Pass(), size)
        self.assertLess(len(set(np.concatenate([part for q in range(4) for part in alone(q)]))), .8 * parts)
        # An epoch that is longer than a pass goes on with the next one.
        self.assertEqual(len(list(A.lessons(Pass(), 9 * size)(0))), 9 * size)

    def test_tidy(self):
        """Every part removes those before it, but the last of a pass. One that is open elsewhere, which Windows refuses, goes with the next."""
        import all_improvements as A

        def left(*, open_until, all_shards):
            with tempfile.TemporaryDirectory() as tmp:
                paths, unlink, parts = [Path(tmp) / f"bot_{n}.pt" for n in range(1, 7)], Path.unlink, []

                def refuse(path, **how):
                    if path == paths[1] and len(parts) < open_until:
                        raise PermissionError(13, "used by another process")
                    unlink(path, **how)
                for n, path in enumerate(paths):
                    path.touch()
                    with mock.patch.object(Path, "unlink", refuse):
                        A.tidy(paths[:n], all_shards)
                    parts.append([int(p.stem[4:]) for p in sorted(Path(tmp).iterdir())])
                return parts
        self.assertEqual(left(open_until=0, all_shards=True), [[1], [2], [3], [4], [4, 5], [4, 6]])
        self.assertEqual(left(open_until=4, all_shards=True), [[1], [2], [2, 3], [2, 4], [4, 5], [4, 6]])
        self.assertEqual(left(open_until=3, all_shards=False), [[1], [2], [2, 3], [4], [5], [6]])

    def test_fetch(self):
        """The furthest checkpoint in the Downloads folder is taken, unless this PC is as far."""
        import all_improvements as A

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(Path, "home", lambda: Path(tmp)):
            here, there = Path(tmp) / "bots", Path(tmp) / "Downloads"
            here.mkdir()
            there.mkdir()
            paths = [here / f"bot_{n}.pt" for n in range(1, 9)]
            for n in 1, 3:
                paths[n].write_text(f"here {n}")
            for n in 2, 3:
                (there / paths[n].name).write_text(f"there {n}")
            A.fetch(paths)
            self.assertEqual(sorted(p.read_text() for p in here.iterdir()), ["here 1", "here 3"])
            for n in 5, 6:
                (there / paths[n].name).write_text(f"there {n}")
            A.fetch(paths)
            self.assertEqual(sorted(p.read_text() for p in here.iterdir()), ["here 1", "here 3", "there 6"])

    def test_compiled(self):
        """The network is only compiled where that can work, and nothing that goes wrong with it stops a training."""
        from argparse import Namespace
        import all_improvements as A
        with mock.patch.object(A, "bring_triton", return_value="") as bring:
            self.assertEqual(A.compiled(Namespace(device="cuda", ffn="own")), "reduce-overhead")
            self.assertFalse(A.compiled(Namespace(device="cuda", ffn="split")))
            self.assertFalse(A.compiled(Namespace(device="cpu", ffn="own")))
            self.assertEqual(bring.call_count, 1)
            bring.return_value = "no triton is known to go with PyTorch 9"
            self.assertFalse(A.compiled(Namespace(device="cuda", ffn="own")))
            bring.side_effect = OSError("no network")
            self.assertFalse(A.compiled(Namespace(device="cuda", ffn="own")))

    def test_nexto(self):
        """A quarter of every batch is Nexto's play: what it saw, the same move by its number in our table, and learned kick-offs too."""
        import json
        import all_improvements as A
        from bc_loader import load_action_table
        from every_play import KEPT, _signature
        from more_shards import nexto_parts

        n, table = 5000, load_action_table()
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            folder = Path("shard_00000")
            folder.mkdir()
            inputs = np.zeros((n, len(KEPT)), np.float16)
            inputs[:, A.HIT], inputs[:, 20] = 1, 9
            for name, values in {"inputs": inputs, "moves": np.full((n, 12), 5, np.int16), "odds": np.full((n, 12), 1 / 12, np.float16),
                                 "plans": np.full((n, 2), 3, np.int8), "how_good": np.full(n, .8, np.float16)}.items():
                np.save(folder / f"{name}.npy", values)
            (folder / "manifest.json").write_text(json.dumps({"signature": _signature(), "rows": n}))
            seen, did = collect_nexto(Path("data"), 1500)
            plays = A.Lessons([folder], "cpu", 4000, nexto=A.NEXTO)
            first, again, other = ([b for b in plays(*k)] for k in ((0,), (0,), (0, .25)))
            unseen = sum(len(b.top1) for b in A.NextoPlay("validation", plays, 100)(0))
            with self.assertRaisesRegex(SystemExit, "the new labels of .* are missing. plain_nexto.py makes them"):
                A.Lessons([folder], "cpu", 4000, nexto=A.NEXTO, plain=True)
            likely = {}
            for part, number in [*nexto_parts("train"), *nexto_parts("validation")]:  # a move by its place among the inputs, so that no row gets another one's
                x, to = np.load(part / "obs.npy"), answers(part)
                moves = (np.abs(x[:, :1]) * 1000 + np.arange(12)).astype(int) % 90
                odds = np.repeat(np.linspace(.2, .01, 12)[None], len(x), 0).astype(np.float16)
                likely[part] = {tuple(row[[0, 1, 2, 48]]): number[m] for row, m in zip(x, moves)}
                to.mkdir(parents=True)
                np.save(to / "moves.npy", moves.astype(np.uint8))
                np.save(to / "odds.npy", odds)
                (to / "complete.json").write_text("{}")
            plain = [*A.Lessons([folder], "cpu", 4000, nexto=A.NEXTO, plain=True)(0)]
        self.assertEqual((plays.nexto.rows, unseen), (3000, 300))
        people = A.BATCH - A.NEXTO
        likely = {k: v for part in likely.values() for k, v in part.items()}
        for batch in plain:
            rows, hit = np_cat(batch.objects)[-A.NEXTO:].numpy().astype(np.float16), np_cat(batch.objects)[-A.NEXTO:, A.HIT] > .5
            for row, m, odds, top in zip(rows[hit], batch.topk_ids[-A.NEXTO:][hit], batch.topk_probs[-A.NEXTO:][hit], batch.top1[-A.NEXTO:][hit]):
                np.testing.assert_array_equal(m, likely[tuple(row[[0, 1, 2, 48]])])
                self.assertEqual(top, m[0])
                np.testing.assert_allclose(odds, np.linspace(.2, .01, 12), atol=1e-3)
        self.assertEqual([len(b.top1) - A.NEXTO for b in first], [people, people, people, n - 3 * people])
        for others, same in (again, True), (other, False):
            hits = [np_cat(a.objects)[-A.NEXTO:, A.HIT] > .5 for a in first]  # the kick-offs are drawn anew each time
            self.assertEqual(all((a.top1[-A.NEXTO:] == b.top1[-A.NEXTO:])[hit].all() for a, b, hit in zip(first, others, hits)), same)
        self.assertTrue(all((b.top1[:-A.NEXTO] == 5).all() for b in first))
        x, move = (np.concatenate(v) for v in zip(*((np_cat(b.objects)[-A.NEXTO:], b.top1[-A.NEXTO:].numpy()) for b in first)))
        self.assertTrue(all((b.topk_probs[-A.NEXTO:, 0] == 1).all() and (b.topk_probs[-A.NEXTO:, 1:] == 0).all() for b in first))
        self.assertTrue((x[:, [6, 7, 8, 57, 58, 60, 61, 62, 63]] == 0).all())
        hit = x[:, A.HIT] > .5
        self.assertTrue(.02 < 1 - hit.mean() < .9)
        shown = [*range(6), *range(9, 57), *range(64, 234)]
        for row, m in zip(x[hit][:200], move[hit]):
            same = np.abs(seen[:, shown] - row[shown]).max(1) < 2e-3
            self.assertTrue(same.any() and (did[same] == table[m]).all(1).any())
        self.assertGreater((table[move[~hit], 0] > .99).mean(), .6)  # the learned kick-offs, not Nexto's random ones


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


def collect_nexto(folder, n):
    """Two parts of live rows as nexto_bc.py keeps them, the moves drawn at random from Nexto's table in another order. Returns what was seen and done."""
    from nexto_bc import Match
    from rlgym.rocket_league.action_parsers import LookupTableAction

    rng, match, x = np.random.default_rng(3), Match(), []
    table = rng.permutation(np.array(LookupTableAction.make_lookup_table(), np.float32))
    move = rng.integers(0, 90, (n, 2))
    match.new_game()
    for step in range(n):
        x.append(match.observation())
        if step == 100:  # nobody would hit the ball, so it falls on a car
            ball = match.engine._arena.ball.get_state()
            ball.pos = match.engine._arena.get_cars()[0].get_state().pos
            match.engine._arena.ball.set_state(ball)
        match.step(table[move[step]])
    match.close()
    x = np.array(x, np.float16)
    for name, k, rows in ("nexto_exact_v3/train/part_0000", 0, n), ("nexto_exact_more/train/part_0000", 1, n), ("nexto_exact_v3/validation/part_0000", 0, 300):
        part = folder / name
        part.mkdir(parents=True)
        np.save(part / "obs.npy", x[-rows:, k])
        np.save(part / "actions.npy", move[-rows:, k].astype(np.uint8))
        (part / "complete.json").write_text("{}")
        np.save(part.parent.parent / "action_table.npy", table)
    return np.concatenate([x[:, 0], x[:, 1]]).astype(np.float32), table[move.T.ravel()]


def plain_labels(data):
    """What plain_nexto.py writes for the rows of collect_nexto. Here 12 moves are always as likely."""
    for part in data.glob("nexto_exact_*/*/part_*"):
        to, rows = answers(part), len(np.load(part / "actions.npy"))
        to.mkdir(parents=True)
        np.save(to / "moves.npy", np.tile(np.arange(12, dtype=np.uint8), (rows, 1)))
        np.save(to / "odds.npy", np.full((rows, 12), 1 / 12, np.float16))
        (to / "complete.json").write_text("{}")


class SmallPC:
    """A folder like the PC's: three shards or more, the older bots, and a viewer that writes down what it's sent."""

    def __init__(self, tmp, shards):
        import torch
        from main import Model

        self.root = Path(tmp) / "RocketPreTrain"
        make_pc(self.root)
        self.inner, nexto = self.root / "RocketPreTrain", self.root / "checkpoints/nexto_exact"
        for i in range(1, shards):
            write_shard(self.inner / "data", make_late(drive(i)), i)
        model = Model()
        self.optim = torch.optim.AdamW(model.parameters())
        for w in model.parameters():
            w.grad = torch.zeros_like(w)
        self.optim.step()
        same = {"model": model.state_dict(), "average": model.state_dict()}
        for k in 4, 5:  # it went on after the bot that counts here
            self.older(self.inner / f"checkpoint_v4_no-spin-on-time_cccc-lead21-mean_{k}.pt", 9_701_376 * k, same)
        taught = torch.load(nexto / "epoch_001.pt", weights_only=True)
        for k in 1, 3:
            self.older(nexto / f"epoch_{k:03d}.pt", 5_038_080 * k, taught)
        self.env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1"}
        if os.name != "nt":
            viewer = Path(tmp) / "rocket_league_BC/RocketBC"
            viewer.mkdir(parents=True)
            self.env["HOME"] = tmp
            (viewer / "rlviser.exe").touch()
            (viewer / "rlviser").write_text(FAKE)
            (viewer / "rlviser").chmod(0o755)
        elif not (Path.home() / "rocket_league_BC/RocketBC/rlviser.exe").is_file():
            raise unittest.SkipTest("RocketBC is not here")
        self.command = [sys.executable, str(REPO / "remote/all_improvements.py"), "--device", "cpu", "--workers", "2", "--games", "4", "--steps", "40"]

    def older(self, path, rows, like):
        """A bot that says it was trained on so many rows."""
        import torch
        saved = {**like, "optimizer": self.optim.state_dict()}
        for state in saved["optimizer"]["state"].values():
            state["step"] = torch.tensor(float(rows // 2048))
        torch.save(saved, path)

    def start(self, *more, out=subprocess.PIPE):
        return subprocess.Popen([*self.command, *more], cwd=self.root, env=self.env, text=True, encoding="utf-8", stdin=subprocess.PIPE,
                                stdout=out, stderr=subprocess.STDOUT)

    def run(self, *more, code=0):
        job = self.start(*more)
        out = job.communicate("q\n", timeout=1800)[0]  # three minutes on most of GitHub's machines, more than 15 on its slowest
        print(out)
        if job.returncode != code:
            raise AssertionError(f"{more} ended with {job.returncode} instead of {code}")
        return out

    def stop_after(self, checkpoint, *more):
        """Start the job, and close its window as soon as this checkpoint is there. Returns what it said until then."""
        with tempfile.TemporaryFile() as out:
            job, end = self.start(*more, out=out), time.monotonic() + 600
            while not checkpoint.exists() and time.monotonic() < end and job.poll() is None:
                time.sleep(.05)
            ended = job.poll()
            job.kill()
            job.wait()
            out.seek(0)
            said = out.read().decode("utf-8", "replace")
            if not checkpoint.exists():
                print(said)
                raise AssertionError(f"{checkpoint.name} was never written, exit code {ended}, {platform.processor()}")
        time.sleep(1)
        return said

    def files(self):
        return {name: content for name, content in hashes(self.root).items() if name.suffix != ".alive"}

    def trained(self):
        return sorted(p.name.removeprefix("checkpoint_v4_all-improvements")[1:] for p in self.inner.glob("checkpoint_v4_all*"))


def played(out):
    """The matches in the summary, as pairs."""
    return [tuple(name.strip() for name in line.split(" won ")[0].split(" v ")) for line in out.split("=== Summary")[1].split("===")[0].strip().splitlines()]


class TestAllImprovements(unittest.TestCase):
    def test_whole_job(self):
        import torch

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = SmallPC(tmp, 3)
            pc.command += ["--lessons", "8"]
            before = pc.files()
            self.assertIn("shards [3] or their labels aren't here", pc.run("--shards", "3", code=1))
            self.assertEqual(pc.files(), before)

            # The second window waits for the first, which is closed after the first quarter of the training.
            pc.command += ["--shards", "2"]
            quarter = [pc.inner / f"checkpoint_v4_all-improvements_2-mean_{k}.pt" for k in range(1, 5)]
            pc.stop_after(quarter[0])
            tanks = torch.load(next(q for q in quarter if q.exists()), weights_only=True)["tanks"]

            scores = pc.start("--scores")
            out = pc.run()
            self.assertNotIn("a small network learns", out)
            self.assertNotIn("1 of 4 quarters", out)
            self.assertIn("4 of 4 quarters", out)
            self.assertRegex(out, r"loss \d\.\d+, its likeliest move is the person's \d+\.\d% of the time")
            self.assertNotIn("=== Matches", out)
            scored = scores.communicate(timeout=600)[0]
            print(scored)
            self.assertEqual(scores.returncode, 0)
            self.assertIn("The training runs in the other window", scored)
            self.assertEqual(played(scored), [(NEW + COOL, BEFORE + COOL), (NEW + COOL, NEXTO + COOL), (NEW + FLICKS, NEXTO + FLICKS), (NEW + BOTH, BEFORE + COOL)])
            self.assertIn(f"BLUE = {NEW + COOL}    ORANGE = {BEFORE + COOL}", out)
            self.assertIn(f"2  {NEW + COOL} (blue) vs {NEXTO + COOL} (orange)\n", out)
            self.assertEqual(pc.trained(), ["2-mean_4.pt"])
            after = pc.files()
            self.assertEqual({k: after[k] for k in before}, before)

            saved = torch.load(quarter[3], weights_only=True)
            self.assertEqual(int(saved["optimizer"]["state"][0]["step"]), 8)
            self.assertTrue(all(torch.equal(v, saved["tanks"][name]) for name, v in tanks.items()))
            self.assertIn("encoder.sight.mu", saved["average"])
            self.assertTrue(saved["optimizer"]["param_groups"][0]["matrices"])

            out = pc.run()  # finished: only the viewer opens
            self.assertNotIn("Training: ", out)
            self.assertIn(f"BLUE = {NEW + COOL}    ORANGE = {BEFORE + COOL}", out)
            self.assertNotIn("=== Matches", pc.run("--scores"))
            self.assertNotIn("=== The viewer", pc.run("--no-viewer"))
            self.assertEqual(pc.files(), after)

            self.assertIn("rows that the Nexto bot learned from are missing", pc.run("--nexto", code=1))
            collect_nexto(pc.root / "data", 300)
            usual, pc.command = pc.command, [sys.executable, "-c", GROWS, *pc.command[2:]]
            out = pc.run("--nexto")  # a change on trial leaves the bot without it alone, and meets it
            pc.command = usual
            self.assertIn("after each of three: 2.0, 2.4, 2.8 GB", out)
            self.assertIn("quarters of the training", out.split("stay in the graphics card's memory, 3.2 GB by now")[1])  # it goes on after the first of them
            self.assertRegex(out, r"600 rows of Nexto's own play, 512 in every batch of 2,048. It sees each about 6\.8 times")
            self.assertRegex(out, r"On Nexto's play in matches that it hasn't seen: loss \d\.\d+")
            self.assertIn("4 of 4 quarters", out)
            self.assertEqual(pc.trained(), ["2-mean_4.pt", "with-Nexto_2-mean_4.pt"])
            fixed = NEW.replace(" improvements ", " improvements with Nexto ")
            self.assertIn(f"1  {fixed + COOL} (blue) vs {NEW + COOL} (orange)\n", out)
            files = pc.files()
            self.assertEqual({k: files[k] for k in after}, after)
            second = pc.inner / "checkpoint_v4_all-improvements-flicks_2-mean_4.pt"
            shutil.copy(pc.inner / "checkpoint_v4_all-improvements-with-Nexto_2-mean_4.pt", second)
            out = pc.run("--fix", "flicks", "--before", "with Nexto")  # the next one can meet the bot of the change before it
            self.assertIn(f"1  {fixed.replace('with Nexto', 'flicks') + COOL} (blue) vs {fixed + COOL} (orange)\n", out)
            second.unlink()

            plain_labels(pc.root / "data")
            self.assertIn("--plain is for --nexto", pc.run("--plain", code=2))
            usual, pc.command = pc.command, [sys.executable, "-c", NO_COMPILER, *pc.command[2:]]
            out = pc.run("--nexto", "--plain", "--no-viewer")  # its labels say that 12 moves are as likely: nobody foresees more
            pc.command = usual
            self.assertIn("no compiler here", out)
            self.assertIn("goes on without that and takes longer", out)
            self.assertNotIn("AdamW", out)
            self.assertGreater(float(re.findall(r"On Nexto's play in matches that it hasn't seen: loss (\d+\.\d+)", out)[-1]), 2.4)
            self.assertEqual(pc.trained(), ["2-mean_4.pt", "with-Nexto-plain_2-mean_4.pt", "with-Nexto_2-mean_4.pt"])
            after = pc.files()
            self.assertEqual({k: after[k] for k in files}, files)

            check = subprocess.run([sys.executable, str(REPO / "remote/first_touch.py"), "--device", "cpu", "--shards", "2"], cwd=pc.root, env=pc.env,
                                   text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
            print(check.stdout)
            self.assertEqual(check.returncode, 0)
            self.assertRegex(check.stdout, r"all improvements +never seen +loss +\d+\.\d+, agreed +\d+\.\d%   loss \d+\.\d+")
            self.assertEqual(pc.files(), after)

    def test_all_shards(self):
        """A night over every shard but one with Nexto's play and its plain labels in every batch, closed in its second pass. A shard
        that comes in later doesn't change what it learns from."""
        import torch

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = SmallPC(tmp, 4)
            pc.command += ["--all", "--nexto", "--plain", "--more", "0", "--before", "with-Nexto", "--passes", "2", "--shards", "1", "--fewest", "3"]
            ten = pc.inner / "checkpoint_v4_all-improvements-with-Nexto_1-mean_4.pt"
            collect_nexto(pc.root / "data", 300)
            plain_labels(pc.root / "data")
            before = pc.files()
            self.assertIn("4 shards are ready. It needs 9 to learn from", pc.run("--fewest", "9", code=1))

            piece = [pc.inner / f"checkpoint_v4_all-improvements-with-Nexto-plain_all-mean_{k}.pt" for k in range(1, 9)]
            pc.stop_after(piece[4])
            first = torch.load(piece[3], weights_only=True)
            self.assertEqual(first["shards"], [0, 2, 3])
            torch.save({k: v for k, v in first.items() if k != "shards"}, ten)  # the bot of the ten shards
            write_shard(pc.inner / "data", make_late(drive(4)), 4)

            scores = pc.start("--scores")
            out = pc.run()
            self.assertIn("5 shards with labels are here, 1 of them still have to be prepared", out)
            self.assertNotIn("4 of 8 quarters", out)
            self.assertIn("8 of 8 quarters of a pass", out)
            self.assertRegex(out, r"600 rows of Nexto's own play, 512 in every batch")
            self.assertRegex(out, r"On Nexto's play in matches that it hasn't seen: loss \d\.\d+")
            self.assertIn("New labels for 0 rows of Nexto's own play, 3 of 3 parts are done", out)
            self.assertEqual(pc.trained(), ["with-Nexto-plain_all-mean_4.pt", "with-Nexto-plain_all-mean_8.pt", "with-Nexto_1-mean_4.pt"])
            last = torch.load(piece[7], weights_only=True)
            self.assertEqual(last["shards"], [0, 2, 3])
            steps = [int(saved["optimizer"]["state"][0]["step"]) for saved in (first, last)]
            self.assertEqual(steps[1], 2 * steps[0])
            scored = scores.communicate(timeout=600)[0]
            print(scored)
            self.assertEqual(scores.returncode, 0)
            half, new = (f"big run bot 3 shards {step * 2048 / 1e6:.0f}M rows" for step in steps)
            best = NEW.replace("all improvements", "current best")
            self.assertEqual(played(scored), [(half + COOL, best + COOL), (new + COOL, best + COOL), (new + COOL, NEXTO + COOL), (new + FLICKS, NEXTO + FLICKS), (new + BOTH, best + COOL)])
            self.assertIn(f"BLUE = {new + COOL}    ORANGE = {best + COOL}", out)
            after = pc.files()
            self.assertEqual({k: after[k] for k in before}, before)

            out = pc.run("--watch")
            self.assertIn(f"BLUE = {new + COOL}    ORANGE = {best + COOL}\nFAIR MATCH", out)
            self.assertIn(f"1  {new + COOL} (blue) vs {best + COOL} (orange). In 256 games blue won ", out)
            self.assertEqual(pc.files(), after)

            # networks of another size or kind learn the same, and play the big run bot after the same pass
            wide = "encoder.ball_encoder.fc2.weight"
            for size, file, called, layer in ((["--quick", "64"], "quick-64", "quick bot 64", "net.0.weight"), (["--width", "64"], "64-wide", "big run bot 64 wide", wide),
                                              (["--width", "64", "--ffn", "split"], "64-wide-shared-plus-own-FFNs", "big run bot 64 wide shared plus own FFNs", wide)):
                out = pc.run(*size, "--passes", "1", "--no-viewer")
                self.assertIn("4 of 4 quarters of a pass", out)
                self.assertEqual("The own part next to the shared one: own car" in out, "--ffn" in size)
                net = torch.load(pc.inner / f"checkpoint_v4_all-improvements-with-Nexto-plain-{file}_all-mean_4.pt", weights_only=True)
                self.assertEqual(len(net["average"][layer]), 64)
                self.assertEqual("transformer.blocks.0.fwd.shared.fc1.weight" in net["average"], "--ffn" in size)
                bot = f"{called} 4 shards {int(net['optimizer']['state'][0]['step']) * 2048 / 1e6:.0f}M rows"
                self.assertEqual(played(pc.run(*size, "--passes", "1", "--scores"))[:2], [(bot + COOL, half + COOL), (bot + COOL, best + COOL)])

            # The viewer shows such a bot as it is, in the middle of a pass too, against the finished big run bot.
            done = [pc.inner / f"checkpoint_v4_all-improvements-with-Nexto-plain-64-wide_all-mean_{k}.pt" for k in (4, 5)]
            net["optimizer"]["state"][0]["step"] = torch.tensor(3000.)  # so that its name isn't that of the bot after a pass
            torch.save(net | {"epoch": 5}, done[1])
            wide_bot = "big run bot 64 wide 4 shards"
            out = pc.run("--width", "64", "--watch")
            self.assertRegex(out, rf"BLUE = {wide_bot} 6M rows{COOL}    ORANGE = {re.escape(new + COOL)}\nFAIR MATCH")
            self.assertRegex(out, rf"2  {wide_bot} 6M rows{COOL} \(blue\) vs {re.escape(best + COOL)}")
            self.assertRegex(out, rf"3  {wide_bot} 0M rows{COOL} \(blue\) vs {re.escape(half + COOL)} \(orange\)")
            done[1].unlink()

            # A second night: the big run has done its five passes, a sixth goes on from there and plays the bot after five.
            five, six = (pc.inner / f"checkpoint_v4_all-improvements-with-Nexto-plain_all-mean_{n}.pt" for n in (20, 24))
            torch.save(last | {"epoch": 20}, five)
            piece[3].unlink()
            piece[7].unlink()
            out = pc.run("--passes", "6", "--no-viewer")
            self.assertNotIn("20 of 24 quarters", out)
            self.assertIn("24 of 24 quarters of a pass", out)
            longer = torch.load(six, weights_only=True)
            self.assertEqual(longer["shards"], [0, 2, 3])
            self.assertGreater(longer["optimizer"]["state"][0]["step"], last["optimizer"]["state"][0]["step"])
            torch.save(last | {"epoch": 20, "shards": [0, 2]}, five)  # only so that the two have different names in this small copy
            finished = new.replace("3 shards", "2 shards")
            self.assertEqual(played(pc.run("--passes", "6", "--scores"))[:3], [(finished + COOL, best + COOL), (new + COOL, finished + COOL), (new + COOL, best + COOL)])


if __name__ == "__main__":
    unittest.main()
