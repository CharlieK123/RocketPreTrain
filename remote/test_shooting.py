"""shooting.py: which touches are shots on target, what a good try is, what a move is worth, and the rows that come back."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import RocketSim as rs
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import reenact as P  # noqa: E402
import shooting as S  # noqa: E402
from every_play import unfold  # noqa: E402
from test_reenact import TABLE, shard  # noqa: E402

GO = int(np.flatnonzero((TABLE == [1, 0, 0, 0, 0, 0, 1, 0]).all(1))[0])  # straight ahead with boost
STOP = int(np.flatnonzero((TABLE == [-1, 0, 0, 0, 0, 0, 0, 0]).all(1))[0])  # brakes


def recorded(side=0., rows=45):
    """A player drives into the ball, which lies in front of the goal, `side` units off the line that the car takes. What the player saw, and whether they touched the ball."""
    field = P.Field(P.TRIES, TABLE)
    car, ball, other = np.zeros((1, 26), np.float32), np.array([[side, 2500, 93, 0, 0, 0, 0, 0, 0]], np.float32), np.zeros((1, 26), np.float32)
    car[0, P.PLACE], car[0, P.AHEAD], car[0, P.RIGHT], car[0, P.UP], car[0, P.BOOST], car[0, P.DOWN] = (0, 1000, 17), (0, 1, 0), (-1, 0, 0), (0, 0, 1), 100, 1
    other[0], other[0, P.PLACE] = car[0], (3500, -4500, 17)
    field.begin(np.zeros((1, 1), int), car, ball, np.zeros((1, 34)), np.zeros(1))
    seen, hits, one = [], [], np.zeros(1, int)
    for _ in range(rows):
        seen.append(field.see(one, other)[0])
        field.step(one, np.array([GO]))
        hits.append(field.touched[0])
        if field.ball[0, 1] > 5120:
            break
    return unfold(torch.from_numpy(np.array(seen))).numpy(), np.array(hits)


class TestShooting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.field = P.Field(2 * P.TRIES, TABLE)

    def folder(self, name, *play):
        seen, hits = play
        return shard(Path(self.tmp.name) / name, seen, np.full(len(seen), GO), hits)

    def test_way_in(self):
        """A ball that flies at the goal is in when the simulator says so, others aren't."""
        ball, arena = rs.BallState(), self.field.arenas[0]
        for place, speed, wanted in ((0, 2500, True), (0, -2500, False), (2500, 2500, False), (0, 300, False)):
            ball.pos, ball.vel = rs.Vec(place, 3000, 300), rs.Vec(0, speed, 0)
            arena.ball.set_state(ball)
            way = S.way_in(arena)
            self.assertEqual(way >= 0, wanted, (place, speed))
        ball.pos, ball.vel = rs.Vec(0, 3000, 300), rs.Vec(0, 2500, 0)
        arena.ball.set_state(ball)
        way, before = S.way_in(arena), arena.blue_score
        for k in range(way):
            self.assertEqual(arena.blue_score, before)
            arena.step(P.TICKS)
        self.assertEqual(arena.blue_score, before + 1)

    def test_shots(self):
        """Of two plays the one whose ball goes in is a shot, and tries begin in the rows before its first touch."""
        good, wide = recorded(), recorded(60.)
        shots = S.Shots(self.folder("good", *good), self.field.arenas[0])
        touched = np.flatnonzero(good[1])
        self.assertEqual((shots.first.tolist(), shots.last.tolist(), shots.room.tolist()), ([touched[0]], [touched[-1]], [touched[0]]))
        self.assertLess(abs(touched[-1] + S.AFTER + shots.soon[0] - len(good[0])), 4)  # the play ends as the ball crosses the line
        self.assertTrue(wide[1].any())
        self.assertEqual(len(S.Shots(self.folder("wide", *wide), self.field.arenas[0]).last), 0)
        which, back = shots.deal(5, np.random.default_rng(0))
        self.assertEqual(which.tolist(), [0] * 5)
        self.assertTrue((back >= S.BACK[0]).all() and (back <= min(S.BACK[1], shots.room[0])).all() and (np.diff(back) >= 0).all())

    def test_tries(self):
        """The tries that drive as the player did send their ball in, those that brake never touch it. Rows end with the last touch."""
        shots = S.Shots(self.folder("good", *recorded()), self.field.arenas[0])
        runs, back, now, place = np.arange(2 * P.TRIES) % 4 == 0, np.array([8, 12]), [], self.field.place

        def noted(who, *more):
            now[:] = who.tolist()
            place(who, *more)

        def ask(inputs, tanks, draws):
            self.assertEqual((len(inputs), len(tanks), draws), (len(now), len(now), 1))
            return np.where(runs[now], GO, STOP)

        with mock.patch.object(self.field, "place", noted):
            seen, pressed, told, rows, good = S.shoot(self.field, shots, np.zeros(2, int), back, ask, np.random.default_rng(0))
        self.assertEqual(good.tolist(), runs.tolist())
        until = np.repeat(back, P.TRIES) + shots.last[0] - shots.first[0]  # the player's last touch, in rows since the try began
        self.assertLessEqual(np.abs(rows - 1 - until)[runs].max(), 1)
        self.assertEqual(rows[~runs].tolist(), (until + S.LATE)[~runs].tolist())
        self.assertEqual({len(seen), len(pressed), len(told)}, {rows.sum()})
        self.assertTrue((pressed == np.repeat(np.where(runs, GO, STOP), rows)).all() and (told == -1).all())
        begun = np.repeat(shots.rows(shots.first[0] - back), P.TRIES, 0)
        self.assertLess(np.abs(seen[np.cumsum(rows) - rows] - begun)[:, :20].max(), 2e-3)  # each try begins where the player was

    def test_gains(self):
        """A move gains what the chance grows by, and a share of what comes after it. The last one ends in 1 or 0."""
        with mock.patch.object(S, "AHEAD", .5):
            gain = S.gains(np.array([.2, .4, .8, .5]), np.array([3, 1]), np.array([True, False]))
        np.testing.assert_allclose(gain, [.2 + .5 * (.4 + .5 * .2), .4 + .5 * .2, .2, -.5])

    def test_judge(self):
        """The judge finds out what good tries have in common."""
        rng = np.random.default_rng(0)
        x, rows = rng.normal(0, .3, (12_000, 98)).astype(np.float16), np.full(1200, 10)
        good = x[::10, 26] > .2
        x[:, 26] = np.repeat(x[::10, 26], 10)
        out = io.StringIO()
        with mock.patch.object(S, "PASSES", 20), contextlib.redirect_stdout(out):
            chance = S.judged(x, rows, good, "cpu", 0)
        self.assertIn("The judge's loss", out.getvalue())
        self.assertGreater(chance[np.repeat(good, rows)].mean(), .8)
        self.assertLess(chance[~np.repeat(good, rows)].mean(), .2)

    def test_lessons(self):
        """From shards and a bot to rows as the shards have them."""
        from main import Model

        folders = [self.folder("one", *recorded()), self.folder("two", *recorded(10.)), self.folder("none", *recorded(60.))]
        torch.manual_seed(0)
        weights = Model().state_dict()
        torch.save({"average": weights}, Path(self.tmp.name) / "bot.pt")
        out = io.StringIO()
        with mock.patch.object(S, "PART", 4), mock.patch.object(S, "LATE", 30), contextlib.redirect_stdout(out):
            seen, moves = S.lessons(Path(self.tmp.name) / "bot.pt", folders, 12, "cpu", workers=2, moments=2)
        self.assertIn("moves are the lesson", out.getvalue())
        self.assertEqual((seen.shape[1], seen.dtype, moves.shape, moves.dtype), (98, np.float16, (len(seen),), np.int16))
        self.assertTrue(len(seen) and np.isfinite(seen).all() and (moves >= 0).all() and (moves < 279).all())


if __name__ == "__main__":
    unittest.main()
