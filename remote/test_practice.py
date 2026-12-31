"""practice.py: moments of a match to go on from, what counts as a dribble, which rows become lessons, and the whole job on a small copy of the PC."""
import contextlib
import copy
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import practice as P
from clean_shards import REAL
from test_all_improvements import COOL, NEW, NEXTO, SmallPC, played
from test_real_nexto import stand_in
from test_reenact import shard
from test_retrain import REPO
from test_shooting import recorded
from bc_loader import load_action_table
from calm import HEIGHT, UP
import nexto_bc
from nexto_bc import Match

TABLE = load_action_table()
# Nexto's files, with a network of its shape that has learned nothing.
FILES = {"agent.py": """
from nexto_batch import Network
from rlgym.rocket_league.action_parsers import LookupTableAction

class Actor(Network):
    def forward(self, seen):
        return super().forward(*seen[:2])[:, None], None

class Agent:
    make_lookup_table = staticmethod(LookupTableAction.make_lookup_table)
    actor = Actor(LookupTableAction.make_lookup_table())
""", "nexto_obs.py": """
import numpy as np
from rlgym.rocket_league.common_values import BOOST_LOCATIONS

class NextoObsBuilder:
    _boost_locations = np.array(BOOST_LOCATIONS)

    def __init__(self, tick_skip):
        pass

    def batched_build_obs(self, states):
        return [(np.pad(states[:, None] / 1000, ((0, 0), (0, 0), (k, 23 - k))), np.zeros((len(states), 37, 24)), np.zeros((len(states), 37))) for k in range(2)]

    def add_actions(self, seen, moves):
        for (q, _, _), move in zip(seen, moves):
            q[:, 0, 24:] = move
"""}


def add_nexto(root):
    package, first = stand_in(root / "nexto"), root / "data/nexto_exact_v3"
    for name, text in FILES.items():
        (package / name).write_text(text)
    first.mkdir(parents=True)
    (first / "manifest.json").write_text(json.dumps({"teacher": {name: nexto_bc.digest(package / name) for name in nexto_bc.REQUIRED}}))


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
    obs[:, HEIGHT], obs[:, UP], obs[:, 9], obs[:, P.CONTACT] = 17 / 2044, 1, 1, 1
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

    def test_hold(self):
        """What the bot did in the held rows stays, whatever their moves say, and the other rows teach it theirs."""
        import torch
        from loader import ObservationBatch
        from model.train import Optimise

        class Net(torch.nn.Linear):
            def forward(self, *objects):
                return super().forward(torch.cat(objects, 1))

        torch.manual_seed(0)
        rows, move = torch.eye(3).repeat(20, 1), torch.tensor([[0], [1], [0]]).repeat(20, 1)
        batch = ObservationBatch(rows.split([1, 2], 1), move[:, 0], move, torch.ones(60, 1), *[None] * 5, heat=torch.tensor([[1.], [.8], [.5]]).repeat(20, 1),
                                 held=torch.tensor([True, False, True]).repeat(20), weight=torch.tensor([1., 1., 0.]).repeat(20))
        start, ends = Net(3, 3), []
        for hold in False, True:
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                model = Optimise(epochs=1, minibatch_size=60, shards=lambda _: [batch] * 300, model=copy.deepcopy(start), device="cpu",
                                 checkpoint_prefix=f"{tmp}/x", lr=3e-2, hold=hold)
            ends.append(model(torch.eye(3)).softmax(1).detach())
        before = start(torch.eye(3)).softmax(1).detach()
        self.assertGreater(ends[0][0, 0], .9)
        torch.testing.assert_close(ends[1][0], before[0], atol=.02, rtol=0)
        self.assertGreater(ends[1][1, 1], .9)
        self.assertLess(ends[1][2, 0], .9)  # its weight is 0, so nobody tells it to press this

    def test_batches(self):
        """Each kind of row has its share of a batch, and only practice teaches moves."""
        import torch
        from every_play import KEPT, TOP
        from loader import OBJ_LENGTHS, ObservationBatch

        class Plays:
            size = 0

            def __call__(self, epoch):
                x = torch.zeros(self.size, 234)
                x[:, 16], x[:, 14], x[: self.size // 4, 50] = 1, 1, 150 / 5120  # the ball lies on every fourth car
                for _ in range(2):
                    yield ObservationBatch(x.split(OBJ_LENGTHS, 1), torch.full((len(x),), 7), torch.full((len(x), TOP), 7), torch.ones(len(x), TOP), *[None] * 5)

        kinds = "reenacted", "shots", "matches", "judged", *P.STARTS
        people, nexto = Path("checkpoint_v4_all-improvements_10-mean_4.pt"), Path("checkpoint_v4_all-improvements-with-Nexto_10-mean_4.pt")
        for number, bot, held in ((1, people, ()), (1, nexto, ("shards",)), *((n, bot, ("shards", "matches")) for n in (2, 3, 4) for bot in (people, nexto))):
            shares = P.ROUNDS[number - 1]
            self.assertEqual(P.held_in(number, bot), held)
            self.assertAlmostEqual(sum(shares.values()), 1)
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                np.savez(f"{tmp}/x.npz", **{f"{what}_{kind}": v for m, kind in enumerate(kinds) if kind in shares
                                            for what, v in (("seen", np.full((300, len(KEPT)), m, np.float16)), ("move", np.full(300, 1000 + m, np.int16)))})
                batches = list(P.Mixed(Plays(), f"{tmp}/x.npz", number, held, 5, "cpu")(0))
            self.assertEqual(len(batches), 5)
            shards = round(P.BATCH * shares["shards"])
            for batch in batches:
                self.assertEqual({len(v) for v in (*batch.objects, batch.top1, batch.topk_ids, batch.topk_probs, batch.heat, batch.held, batch.weight)}, {P.BATCH})
                self.assertTrue((batch.top1[:shards] == 7).all() and (batch.heat[:shards] == 1).all())
                coached = (batch.top1[shards:] == 1000) | (batch.top1[shards:] == 1001)  # reenacted moments and shots, drawn less sharply
                self.assertTrue(torch.equal(batch.heat[shards:, 0], torch.where(coached, .8, .5)))
                self.assertTrue((batch.held[:shards] == bool(held)).all())
                self.assertEqual((batch.weight == 0).nonzero()[:, 0].tolist(), list(range(shards // 4)))
                for m, kind in enumerate(kinds):
                    these = batch.top1 == 1000 + m
                    self.assertAlmostEqual(float(these.sum()) / P.BATCH, shares.get(kind, 0), delta=.01)
                    self.assertTrue((batch.held[these] == (kind in held)).all())

    def test_whole_job(self):
        import torch

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pc = SmallPC(tmp, 3)
            pc.command += ["--lessons", "8", "--shards", "2"]
            practice = [sys.executable, str(REPO / "remote/practice.py"), *pc.command[2:], "--jobs", "2", "--matches", "2", "--tries", "2", "--reenacted", "100", "--shots", "8"]
            pc.command, train = practice, pc.command
            self.assertIn("the bot that is to practise is missing", pc.run(code=1))
            pc.command = train
            pc.run()
            some = pc.inner / "data" / P.A.FOLDER / "shard_00001"
            shutil.rmtree(some)
            seen, hits = recorded()  # cars that press at random never shoot
            shard(some, seen, np.zeros(len(seen), int), hits)
            pc.command, before = practice, pc.files()

            base = pc.inner / "checkpoint_v4_all-improvements_2-mean_4.pt"
            done = [pc.inner / f"checkpoint_v4_all-improvements_2-mean_4-practised-{n}_1.pt" for n in (1, 2, 3)]
            pc.stop_after(done[0])
            scores = pc.start("--scores")
            out = pc.run()
            self.assertNotIn("=== Round 1", out)
            self.assertIn("=== Round 2: a short training, 8 steps", out)
            self.assertRegex(out, r"Practice rows in a batch: \d+ of [\d,]+ \(matches\), \d+ of 32,060 \(flicks\), \d+ of 24,645 \(driving\)")
            self.assertIn("goes on from its own dribbles", out)
            self.assertIn("=== Round 3", out)
            self.assertRegex(out, r"Practice rows in a batch: \d+ of [\d,]+ \(matches\), \d+ of [\d,]+ \(shots\)")
            self.assertNotIn("drives moments", out)
            scored = scores.communicate(timeout=600)[0]
            print(scored)
            self.assertEqual(scores.returncode, 0)
            new = f"{NEW} practised 3 times"
            self.assertEqual(played(scored), [(new + COOL, NEXTO + COOL), (new + COOL, NEW + COOL)])
            self.assertIn(f"BLUE = {new + COOL}    ORANGE = {NEXTO + COOL}", out)

            self.assertNotIn("=== The viewer", pc.run("--no-viewer"))
            after = pc.files()
            self.assertEqual({k: after[k] for k in before if k.name != "all_improvements-matches.json"},
                             {k: v for k, v in before.items() if k.name != "all_improvements-matches.json"})
            old, *later = (torch.load(path, weights_only=True) for path in (base, *done))
            for saved in later:
                self.assertEqual(saved["average"].keys(), old["average"].keys())
                self.assertTrue(all(torch.isfinite(v).all() for v in saved["average"].values()))
                self.assertTrue(all(torch.equal(v, old["tanks"][k]) for k, v in saved["tanks"].items()))
                self.assertEqual(int(saved["optimizer"]["state"][0]["step"]), 8)
            name = "transformer.policy.fc2.weight"
            steps = [float((b["average"][name] - a["average"][name]).norm() / a["average"][name].norm()) for a, b in zip([old, *later], later)]
            self.assertTrue(all(0 < step < .2 for step in steps), steps)
            self.assertNotIn("Round", pc.run().split("=== The viewer")[0])  # finished: only the viewer opens
            self.assertEqual(pc.files(), after)

            out = pc.run("--judged", "--duels", "16", "--steps", "300")
            self.assertNotIn("Round 1", out)  # with the judge it goes on from the same first round
            self.assertRegex(out, r"the judge has learned from [\d,]+ rows")
            self.assertIn(f"practice against {NEW} practised, from goals", out)
            self.assertNotIn(REAL, out)
            self.assertRegex(out, r"Practice rows in a batch: \d+ of [\d,]+ \(matches\),( \d+ of [\d,]+ \(judged\),)? \d+ of 32,060 \(flicks\)")  # these small bots hardly ever score, so there may be nothing to practise
            self.assertIn("=== Round 3", out)
            self.assertIn(f"BLUE = {new}, judged{COOL}    ORANGE = {NEXTO + COOL}", out)
            now = pc.files()
            self.assertEqual({k: now[k] for k in after}, after)
            judged = [torch.load(pc.inner / f"checkpoint_v4_all-improvements_2-mean_4-judged-{n}_1.pt", weights_only=True)["average"][name] for n in (2, 3)]
            self.assertTrue(all(torch.isfinite(v).all() for v in judged))
            self.assertTrue(0 < float((judged[0] - later[0]["average"][name]).norm()) < 2 * float((judged[1] - later[0]["average"][name]).norm()))

            add_nexto(pc.root)
            base.with_name(base.name.replace("improvements", "improvements-with-Nexto")).write_bytes(base.read_bytes())
            out = pc.run("--fix", "with-Nexto", "--judged", "--no-viewer", "--duels", "16", "--steps", "300")
            self.assertIn("(reenacted). Held: shards\n", out)
            self.assertIn(f"practice against {REAL}, from goals", out)


if __name__ == "__main__":
    unittest.main()
