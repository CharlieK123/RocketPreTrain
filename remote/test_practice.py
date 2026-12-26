"""practice.py: moments of a match to go on from, what counts as a dribble, which rows become lessons, and the whole job on a small copy of the PC."""
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import practice as P
from test_all_improvements import COOL, NEW, NEXTO, SmallPC, played
from test_retrain import REPO
from bc_loader import load_action_table
from nexto_bc import Match

TABLE = load_action_table()


def shoot(match, speed):
    """The ball flies into the goal that blue shoots at (speed > 0) or into its own."""
    import RocketSim as rs
    ball = match.engine._arena.ball.get_state()
    ball.pos, ball.vel = rs.Vec(0, 4000 * np.sign(speed), 400), rs.Vec(0, speed, 0)
    match.engine._arena.ball.set_state(ball)
    match.state = match.engine._get_state()


def on_the_roof(n):
    """What a car sees that drives along the floor with the ball on its roof."""
    obs = np.zeros((n, 234), np.float32)
    obs[:, P.HEIGHT], obs[:, P.UP], obs[:, 9], obs[:, P.CONTACT] = 17 / 2044, 1, 1, 1
    obs[:, 3], obs[:, 50] = 1000 / 2300, 130 / 5120
    return obs


class TestPractice(unittest.TestCase):
    def test_moments(self):
        """Matches that go on from a moment see what the first one saw, and stay alike as long as they get the same moves."""
        rng = np.random.default_rng(0)
        first, others = Match(), [Match(), Match()]
        for match in first, *others:
            match.new_game()
        for step in range(200):
            first.step(TABLE[rng.integers(279, size=2)])
            if step == 100:
                shoot(first, 3000)  # after a goal the simulator has new cars
        self.assertEqual(first.scores, [1, 0])
        moment, seen = P.Moment(first, 1), first.observation()
        first.step(TABLE[[0, 0]])
        for again in range(2):
            for match in others:
                moment.go_on(match)
                self.assertLess(np.abs(match.observation() - seen).max(), 1e-5)
                self.assertEqual(match.scores, [1, 0])
            for _ in range(60):
                moves = TABLE[rng.integers(279, size=2)]
                for match in others:
                    match.step(moves)
                np.testing.assert_array_equal(others[0].observation(), others[1].observation())
            self.assertGreater(np.abs(others[0].observation() - seen).max(), .01)

        first.new_game()
        while abs(first.state.cars["blue-0"].physics.position[0]) > 1:
            first.new_game()  # straight behind the ball
        P.Moment(first, 0).go_on(others[0])
        ahead = TABLE[(TABLE == np.float32([1, 0, 0, 0, 0, 0, 1, 0])).all(1)].repeat(2, 0)
        while not others[0].hit and others[0].game_steps < 60:
            others[0].step(ahead)
        self.assertTrue(others[0].hit)  # it still notices when a car touches the ball

    def test_some(self):
        match = Match()
        match.new_game()
        some = P.Some(3, np.random.default_rng(0))
        for side in range(40):
            some.offer(match, side)
        sides = [moment.side for moment in some.moments]
        self.assertEqual(len(set(sides)), 3)
        self.assertGreater(max(sides), 10)

    def test_dribble(self):
        roof, floor, air = on_the_roof(1), on_the_roof(1), on_the_roof(1)
        floor[:, 48], floor[:, 50] = 140 / 5120, 76 / 5120
        air[:, P.CONTACT] = 0
        far = floor.copy()
        far[:, 48] = .5
        no, yes = np.array([False]), np.array([True])
        self.assertEqual([bool(P.pushing(x)[0]) for x in (roof, floor, air, far)], [False, True, False, False])

        dribble = P.Dribble(1)
        rows = [far, roof, roof, far, far, far, roof, air, air, far, *[air] * 3]
        self.assertEqual([bool(dribble(x, no)[0]) for x in rows], [False, True, True, True, True, False, True, True, True, False, False, False, False])
        dribble = P.Dribble(1)
        self.assertEqual(sum(bool(dribble(x, no)[0]) for x in [roof, *[air] * 40]), 1 + P.AIR)
        self.assertFalse(dribble(roof, yes)[0] and dribble(air, yes)[0])

        times = P.Times(1)
        seen = [0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, *[0] * 6, 1, 1, 1, 1, 1]
        self.assertEqual([k for k, s in enumerate(seen) if times(np.array([bool(s)]), no)[0]], [4, 22])

    def test_lesson(self):
        def one(kind, part, touch):
            this = P.Try(kind, 0)
            this.seen, this.move = [np.full(3, k, np.float16) for k in range(len(part))], list(range(len(part)))
            this.part, this.touch = [bool(v) for v in part], [bool(v) for v in touch]
            seen, move = this.lesson()
            self.assertEqual(seen[:, 0].astype(int).tolist(), move.tolist())
            return move.tolist()
        self.assertEqual(one("dribbles", [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0], [0] * 12), [2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(one("pushes", [0] * 8, [0, 1, 0, 1, 0, 0, 0, 0]), [0, 1, 2, 3, 4, 5])
        self.assertEqual(one("pushes", [0] * 4, [0] * 4), [])

    def bot(self):
        """Any network, so that it draws its moves at random."""
        import torch
        torch.manual_seed(0)
        from main import Model
        return SimpleNamespace(model=Model().eval(), tanks=None, told=False, table=TABLE, device="cpu")

    def test_tries(self):
        """Every moment is played on so many times, and each try knows who scored."""
        match = Match()
        match.new_game()
        shoot(match, 3000)
        ours, theirs = P.Moment(match, 0), P.Moment(match, 1)
        match.new_game()
        nobody = P.Moment(match, 0)
        me, other = P.Driver(self.bot(), 0), P.Driver(self.bot(), 1)
        tries = list(P.go_on(me, other, (TABLE, TABLE), {"dribbles": [ours, nobody], "pushes": [theirs]}, 3, 20, 4))
        self.assertEqual(sorted((one.kind, one.number, one.goal) for one in tries),
                         [("dribbles", 0, 1)] * 3 + [("dribbles", 1, 0)] * 3 + [("pushes", 0, -1)] * 3)
        for one in tries:
            self.assertEqual({len(v) for v in (one.seen, one.move, one.part, one.touch)}, {len(one.move)})
            self.assertEqual(len(one.move) == 20, not one.goal)
        still = [one for one in tries if not one.goal]
        np.testing.assert_array_equal(still[0].seen[0], still[1].seen[0])
        self.assertNotEqual(still[0].move, still[1].move)
        self.assertEqual(list(P.go_on(me, other, (TABLE, TABLE), {"dribbles": []}, 3, 20, 4)), [])

    def test_practise(self):
        """What a worker brings back: the rows are what the bot saw, in the form that the shards have too."""
        import torch
        from every_play import unfold

        kept = []

        class Driver(P.Driver):
            def __call__(self, obs):
                seen, move = super().__call__(obs)
                kept.append((seen.copy(), move))
                return seen, move

        job = (("a", "b"), {"a": "a", "b": "b"}, "cpu", 3, 2, 90, {"dribbles": 3, "pushes": 2}, 5, 12, 2)
        with mock.patch.object(P, "opened", lambda *_: self.bot()), mock.patch.object(P, "Driver", Driver), mock.patch.object(P, "carrying", lambda obs: obs[:, 0] < 9), \
                mock.patch.object(P, "pushing", lambda obs: obs[:, 0] > 9), mock.patch.object(P, "SIDE", 4):
            rows, count = P.practise(job)
            self.assertEqual(count["dribbles"][0], 5 * 2)  # each of both matches had one long dribble
            self.assertEqual((count["pushes"].tolist(), len(rows["matches"][1])), ([0, 0, 0], 0))
            with mock.patch.object(P, "carrying", lambda obs: obs[:, 0] > 9):
                rows, count = P.practise(job)
        x, move = rows["matches"]
        self.assertEqual((x.shape, x.dtype, move.dtype), ((len(move), 98), np.float16, np.int16))
        self.assertTrue(20 < len(move) < 180)
        saw, did = (np.concatenate(v) for v in zip(*kept[-180:]))
        full = unfold(torch.from_numpy(x[:20].astype(np.float32))).numpy()
        for row, m in zip(full, move[:20]):
            apart = np.abs(saw - row).max(1)
            self.assertLess(apart.min(), 2e-3)
            self.assertIn(m, did[apart < 2e-3])

    def test_heat(self):
        """A bot that learns the moves it drew itself, at the temperature it drew them, stays as it is. Without that it gets surer."""
        import torch
        from loader import ObservationBatch
        from model.train import Optimise

        class Fixed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.odds = torch.nn.Parameter(torch.tensor([0., .5, 1.]))

            def forward(self, *objects):
                return self.odds.expand(len(objects[0]), 3)

        rng = torch.Generator().manual_seed(0)
        drawn = torch.multinomial((Fixed().odds.detach() / P.HEAT).softmax(0), 400 * 256, replacement=True, generator=rng).view(400, 256, 1)
        ends = []
        for heat in None, torch.full((256, 1), P.HEAT):
            batches = [ObservationBatch((torch.zeros(256, 1),), m[:, 0], m, torch.ones(256, 1), *[None] * 5, heat=heat) for m in drawn]
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                model = Optimise(epochs=1, minibatch_size=256, shards=lambda _: batches, model=Fixed(), device="cpu", checkpoint_prefix=f"{tmp}/x", lr=1e-2)
            odds = model.odds.detach()
            ends.append(float(odds[2] - odds[0]))
        self.assertAlmostEqual(ends[1], 1, delta=.1)
        self.assertGreater(ends[0], 1.8)

    def test_whole_job(self):
        import torch

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = SmallPC(tmp, 3)
            pc.command += ["--lessons", "8", "--shards", "2"]
            practice = [sys.executable, str(REPO / "remote/practice.py"), *pc.command[2:], "--jobs", "2", "--matches", "2", "--tries", "2", "--reenacted", "100"]
            pc.command, train = practice, pc.command
            self.assertIn("the bot that is to practise is missing", pc.run(code=1))
            pc.command = train
            pc.run()
            pc.command, before = practice, pc.files()

            base = pc.inner / "checkpoint_v4_all-improvements_2-mean_4.pt"
            done = [pc.inner / f"checkpoint_v4_all-improvements_2-mean_4-practised-{n}_1.pt" for n in (1, 2)]
            pc.stop_after(done[0])
            scores = pc.start("--scores")
            out = pc.run()
            self.assertNotIn("=== Round 1", out)
            self.assertIn("=== Round 2: a short training, 8 steps", out)
            self.assertRegex(out, r"Practice rows in a batch: 7\d\d of 100 \(reenacted\), \d+ of [\d,]+ \(matches\), \d+ of 32,060 \(flicks\), \d+ of 24,645 \(driving\)")
            scored = scores.communicate(timeout=600)[0]
            print(scored)
            self.assertEqual(scores.returncode, 0)
            new = f"{NEW} practised 2 times"
            self.assertEqual(played(scored), [(new + COOL, NEXTO + COOL), (new + COOL, NEW + COOL)])
            self.assertIn(f"BLUE = {new + COOL}    ORANGE = {NEXTO + COOL}", out)

            after = pc.files()
            self.assertEqual({k: after[k] for k in before if k.name != "all_improvements-matches.json"},
                             {k: v for k, v in before.items() if k.name != "all_improvements-matches.json"})
            old, one, two = (torch.load(path, weights_only=True) for path in (base, *done))
            for saved in one, two:
                self.assertEqual(saved["average"].keys(), old["average"].keys())
                self.assertTrue(all(torch.isfinite(v).all() for v in saved["average"].values()))
                self.assertTrue(all(torch.equal(v, old["tanks"][k]) for k, v in saved["tanks"].items()))
                self.assertEqual(int(saved["optimizer"]["state"][0]["step"]), 8)
            name = "transformer.policy.fc2.weight"
            steps = [float((b["average"][name] - a["average"][name]).norm() / a["average"][name].norm()) for a, b in ((old, one), (one, two))]
            self.assertTrue(all(0 < step < .2 for step in steps), steps)
            self.assertNotIn("Round", pc.run().split("=== The viewer")[0])  # finished: only the viewer opens
            self.assertEqual(pc.files(), after)


if __name__ == "__main__":
    unittest.main()
