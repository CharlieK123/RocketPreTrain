"""judged.py: that its matches are those the bots are watched in, that tries are fair, what the judge learns from, and the whole of it with processes."""
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import RocketSim as rs

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import judged as J  # noqa: E402
from bc_loader import load_action_table  # noqa: E402
from calm import carrying, pushing  # noqa: E402
from clean_shards import REAL  # noqa: E402
from every_play import KEPT  # noqa: E402

TABLE = load_action_table()
KICK_OFF = J.Duels.kick_off
SCORES = 60, 61, 62  # inputs. In practice it stands 0-0


def shoot(duels, i, speed, y=3500):
    """The ball of this match flies along the middle, into the goal that blue shoots at (speed > 0) or into blue's own."""
    ball = duels.arenas[i].ball.get_state()
    ball.pos, ball.vel = rs.Vec(0, float(y * np.sign(speed)), 400), rs.Vec(0, float(speed), 0)
    duels.arenas[i].ball.set_state(ball)
    duels.read([i])


def goals_soon(duels, places, rng):
    """A kick-off after which the ball bounces into one of the goals within 5 seconds."""
    KICK_OFF(duels, places, rng)
    for i in places:
        shoot(duels, i, rng.choice([-1, 1]) * 1400, 0)


def play_with_goals(*args):
    """work(), but with goals: the small bots of this test never score. A process starts with this one."""
    J.Duels.kick_off = goals_soon
    J.work(*args)


class TestJudged(unittest.TestCase):
    def test_same_as_the_matches(self):
        """It sees and simulates what nexto_bc.Match does, in which the bots are watched and scored, and tells Nexto the same."""
        from nexto_batch import from_state
        from nexto_bc import Match
        rng, match, duels = np.random.default_rng(1), Match(), J.Duels(2, [TABLE, TABLE])
        random.seed(1)
        match.new_game()
        for k in range(200):
            x = match.observation()[:, KEPT]
            cars = sorted(match.engine._arena.get_cars(), key=lambda car: car.team == rs.Team.ORANGE)
            pads = np.array(match.engine._arena.get_boost_pads(), object)[match.builder._sim_pad_order]
            state = *(car.get_state() for car in cars), match.engine._arena.ball.get_state()
            duels.load(np.arange(2), ([state], np.array([[p.get_state().cooldown for p in pads]], np.float32), np.array([match.hit]),
                                      np.array([match.remaining], np.float32), np.array([pick[1] if k else -1])), np.zeros(2, int))
            told = *from_state(match.state, match.builder._sim_pad_order), match.previous * [[0], [1]]
            for mine, its in zip(J.RealNexto.sees(SimpleNamespace(table=TABLE), duels.bare()), told):
                np.testing.assert_allclose(mine, [np.reshape(its, mine.shape[1:])] * 2, atol=.01)
            seen = duels.see()
            for i in range(2):
                np.testing.assert_allclose(np.delete(seen[:, i], [KEPT.index(c) for c in SCORES], 1), np.delete(x, [KEPT.index(c) for c in SCORES], 1), atol=1e-5)
            if k % 5 == 0:
                pick = rng.integers(279, size=2)
            match.step(TABLE[pick])
            duels.step(np.repeat(pick[:, None], 2, 1), np.arange(2))
            np.testing.assert_allclose(duels.ball[:, :3], np.repeat(match.state.ball.position[None], 2, 0), atol=.1)
            if match.state.goal_scored:
                break
        self.assertGreater(k, 100)

    def test_goals(self):
        duels = J.Duels(3, [TABLE, TABLE])
        duels.kick_off(np.arange(3), np.random.default_rng(0))
        shoot(duels, 0, 3000, 5000), shoot(duels, 1, -3000, 5000)
        for _ in range(3):
            duels.step(np.zeros((2, 3), int), np.arange(3))
        self.assertEqual(duels.goal.tolist(), [1, -1, 0])
        self.assertEqual(duels.pressed.tolist(), [0, 0, 0])
        duels.kick_off([1], np.random.default_rng(1))
        self.assertEqual(duels.pressed.tolist(), [0, -1, 0])

    def test_matches(self):
        """The moments lie so long before the goals, and every row knows the next goal."""
        rng, duels = np.random.default_rng(2), J.Duels(20, [TABLE, TABLE])
        still = int(np.argmin(np.abs(TABLE).sum(1)))
        asked = []

        def ask(x, fresh, tries):
            asked.append(fresh.copy())
            return np.full((2, 20), still), np.full(20, -1)

        with mock.patch.object(J.Duels, "kick_off", goals_soon):
            found, rest, seen, came, check = J.matches(duels, ask, 320, rng)
        moments = found["goals"]
        self.assertEqual([v.shape for v in rest], [(len(rest[1]), 98), (len(rest[1]),), (len(rest[1]),)])
        self.assertGreater(len(rest[1]), 20 * 320 / J.EVERY * .15)  # the first second of every match doesn't count
        self.assertFalse((carrying(rest[0]) | pushing(rest[0])).any())
        self.assertEqual((set(rest[1]), set(rest[2])), ({still}, {-1}))
        self.assertTrue(asked[0].all())
        goals = sum(fresh.sum() for fresh in asked[1:])
        self.assertGreater(goals, 30)
        self.assertGreater(len(moments), goals * .6)  # some come too soon after the kick-off
        self.assertEqual((len(seen), len(seen)), (len(came), len(check)))
        self.assertGreater(check.mean(), .05)
        half = len(seen) // 2  # first what the blue cars saw, then the orange ones in the same moments
        np.testing.assert_array_equal(came[:half], came[half:, ::-1])
        self.assertEqual((came > 0).sum(1).max(), 1)
        forward = seen[:half, 9:12].astype(float), np.cross(seen[:half, 12:15], seen[:half, 9:12]), seen[:half, 12:15].astype(float)
        way = sum(axis[:, 1] * (seen[:half, 51 + k] + seen[:half, 3 + k]) for k, axis in enumerate(forward))  # the ball's speed towards the other goal
        soon = came[:half].max(1) >= J.worth(20)
        self.assertGreater(soon.mean(), .1)
        np.testing.assert_array_equal((came[:half, 0] > came[:half, 1])[soon], way[soon] > 0)
        for snapshot in moments[:10]:  # nobody moves, so the ball goes on into the goal from there
            duels.load(np.arange(1), snapshot, np.zeros(1, int))
            for k in range(1, 100):
                duels.step(np.full((2, 20), still), np.arange(1))
                if duels.goal[0]:
                    break
            self.assertTrue(J.BEFORE[0] <= k <= J.BEFORE[1], k)

    def test_drill(self):
        """The rows of the tries that the judge likes come back, and all tries of a moment meet the same car."""
        rng, duels = np.random.default_rng(3), J.Duels(2 * J.TRIES, [TABLE, TABLE])
        duels.kick_off(np.arange(len(duels.arenas)), rng)
        moments = [duels.only(duels.snapshot(), k) for k in range(3)]
        gas, brake = (int(np.argmin(np.abs(TABLE - np.array([v, 0, 0, 0, 0, 0, 0, 0])).sum(1))) for v in (1, -1))
        starts = []

        def ask(x, fresh, tries):
            self.assertEqual(tries, J.TRIES)
            if fresh.any():
                starts.append(int(fresh.sum()))
            return np.stack([np.where(rng.random(len(fresh)) < .5, gas, brake), np.full(len(fresh), brake)]), np.full(len(fresh), 3)

        seen, moves, tanks, ended = J.drill(duels, ask, lambda x: x[0, :, 1] - moments[0][0][0][0].pos.y / 6000, moments, rng, seconds=1)
        self.assertEqual(sum(starts), 3 * J.TRIES)
        self.assertEqual(ended.tolist(), [0, 0, 0])
        self.assertEqual(len(seen), len(moves))
        self.assertGreater(len(moves), 3 * 3 * J.GO)
        self.assertGreater((moves == gas).mean(), .55)  # the judge likes places further up the field
        self.assertEqual(set(tanks), {3})

    def test_dribbles(self):
        """A ball that comes to lie on a car is a moment to practise, once, from both cars' sides."""
        duels, still = J.Duels(2, [TABLE, TABLE]), int(np.argmin(np.abs(TABLE).sum(1)))

        def on_the_roofs(duels, places, rng):
            KICK_OFF(duels, places, rng)
            for i in places:  # in match 0 on the blue car, in match 1 on the orange one
                ball = duels.arenas[i].ball.get_state()
                x, y, _ = (duels.me, duels.other)[i][i].get_state().pos.as_tuple()
                ball.pos, ball.vel = rs.Vec(x, y, 150), rs.Vec(0, 0, 0)
                duels.arenas[i].ball.set_state(ball)
            duels.read(places)

        with mock.patch.object(J.Duels, "kick_off", on_the_roofs):
            moments, *_ = J.matches(duels, lambda x, fresh, tries: (np.full((2, 2), still), np.full(2, -1)), 20, np.random.default_rng(0))
        self.assertEqual({kind: len(some) for kind, some in moments.items()}, {"goals": 0, "own dribbles": 1, "their dribbles": 1})
        for i, kind in enumerate(("own dribbles", "their dribbles")):
            duels.load(np.arange(1), moments[kind][0], np.zeros(1, int))
            car = (duels.car, duels.theirs)[i][0]
            self.assertLess(np.linalg.norm(duels.ball[0, :2] - car[:2]), 60)

    def test_no_moments(self):
        duels = J.Duels(J.TRIES, [TABLE, TABLE])
        seen, moves, tanks, ended = J.drill(duels, None, None, [], np.random.default_rng(0))
        self.assertEqual((seen.shape, len(moves), len(tanks), len(ended)), ((0, 98), 0, 0, 0))

    def test_all_score(self):
        """The ball rolls into a goal in every try, so nothing is left to simulate, and no try is better than the others."""
        n = J.TRIES
        for speed, how in (3000, 1), (-3000, -1):
            duels = J.Duels(n, [TABLE, TABLE])
            duels.kick_off(np.arange(n), np.random.default_rng(0))
            shoot(duels, 0, speed, 5000)
            seen, moves, tanks, ended = J.drill(duels, lambda x, fresh, tries: (np.zeros((2, n), int), np.zeros(n, int)), lambda x: np.zeros(n),
                                                [duels.only(duels.snapshot(), 0)], np.random.default_rng(0))
            self.assertEqual((ended.tolist(), len(moves)), ([how], 0))

    def bots(self):
        import torch
        from errand import ErrandNet
        from loader import OBJ_LENGTHS

        class Small(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(sum(OBJ_LENGTHS), 279)

            def forward(self, *parts):
                return self.net(torch.cat(parts, 1))

        torch.manual_seed(0)
        about = dict(table=TABLE, good=0, yaw=False, air=False)
        return {"ours": SimpleNamespace(model=Small(), told=True, tanks=ErrandNet().eval(), **about), "theirs": SimpleNamespace(model=Small(), told=False, tanks=None, **about)}

    def test_luck(self):
        """In practice the other car draws the same in all tries of a moment, the bot doesn't, and it keeps its plan for boost."""
        import torch
        bots = self.bots()
        for bot in bots.values():
            torch.nn.init.zeros_(bot.model.net.weight)
        table, x = J.Table(bots, "cpu", 0), np.random.default_rng(0).normal(size=(2, 64, 98)).astype(np.float32)
        x[:, :, 15], x[:, :, 59], x[:] = .3, 1, x[:, :1]
        plans = []
        for k in range(5):
            [(moves, tanks)] = table.moves([("a", ("ours", "theirs"), x, None, np.full(64, k == 0), 16)])
            mine, theirs = moves.reshape(2, 4, 16)
            self.assertTrue((theirs == theirs[:, :1]).all())
            self.assertGreater(len(np.unique(theirs[:, 0])), 1)
            self.assertGreater(len(np.unique(mine[0])), 8)
            self.assertTrue((tanks.reshape(4, 16) == tanks.reshape(4, 16)[:, :1]).all())
            plans.append(tanks[::16])
        self.assertGreater(np.mean(np.diff(plans, axis=0) == 0), .7)
        [(moves, tanks)] = table.moves([("a", ("theirs", "ours"), x, None, np.ones(64, bool), 1)])
        self.assertEqual(set(tanks), {-1})
        self.assertGreater(len(np.unique(moves[1])), 30)

    def test_judge(self):
        """It learns who scores from where the ball is."""
        rng = np.random.default_rng(5)
        x = rng.normal(size=(6000, 98)).astype(np.float32) * .3
        x[:, 9:15] = [1, 0, 0, 0, 0, 1]
        chance = 1 / (1 + np.exp(-6 * x[:, 48:49]))
        judge, right = J.learn_judge(x.astype(np.float16), np.concatenate([chance, 1 - chance], 1).astype(np.float32), rng.random(6000) < .1, "cpu", steps=150)
        self.assertGreater(right, .8)

    def test_lessons(self):
        """All of it, with two processes. In one of them Nexto drives the other car, and knows its last move."""
        last = []

        def best(bare):
            last.append(bare[:, 95].astype(int))
            return (last[-1] + 1) % 90

        nexto = SimpleNamespace(table=TABLE[:90], best=best)
        with mock.patch.object(J, "work", play_with_goals):
            rows = J.lessons({**self.bots(), REAL: nexto}, "ours", [REAL, "ours"], "cpu", workers=2, count=2 * J.TRIES, rows=150, seconds=1, steps=60)
        self.assertEqual({len(some) for some in last}, {2 * J.TRIES})
        self.assertEqual(set(last[0]), {-1})
        for before, now in zip(last, last[1:150]):  # in the matches
            self.assertTrue(((now == -1) | (now == (before + 1) % 90)).all())
        self.assertGreater(sum((now == -1).sum() for now in last[1:150]), 10)  # after goals
        for kind in "judged", "matches":
            seen, moves = rows[f"seen_{kind}"], rows[f"move_{kind}"]
            self.assertEqual((seen.dtype, moves.dtype, seen.shape), (np.float16, np.int16, (len(moves), 98)))
            self.assertGreater(len(moves), 100)
            self.assertTrue(np.isfinite(seen).all())
            self.assertTrue(((moves >= 0) & (moves < 279)).all())

    def test_failure(self):
        """An error in a process stops the job, and says where it was."""
        bots = self.bots()
        bots["ours"].table = TABLE[:, :7]
        with self.assertRaisesRegex(RuntimeError, "not enough values"):
            J.lessons(bots, "ours", ["theirs"], "cpu", workers=1, count=J.TRIES, rows=5)


if __name__ == "__main__":
    unittest.main("test_judged")  # by this name the processes find play_with_goals
