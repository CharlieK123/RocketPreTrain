"""reenact.py: what the bot sees in the simulator, that it follows a recording, and the rows that come back."""
import itertools
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import RocketSim as rs

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import reenact as P  # noqa: E402
from bc_loader import load_action_table  # noqa: E402
from every_play import FILES, KEPT  # noqa: E402
from nexto_bc import Match  # noqa: E402

TABLE = load_action_table()
UNSEEN = [57, 58, 60, 61, 62, 63]  # clock, scores and kick-off, which the bot isn't shown


def play(seed, rows, hold=4):
    """Two cars that press at random, the blue one mostly towards the ball. What blue sees, its moves, and whether it touches the ball."""
    rng, match = np.random.default_rng(seed), Match()
    random.seed(seed)  # rlgym draws the kick-off with it
    match.new_game()
    seen, moves, hits = [], [], []
    try:
        for k in range(rows):
            x = match.observation()
            if k % hold == 0:
                pick = rng.integers(279, size=2)
                if rng.random() < .8:  # drive at the ball
                    ball = x[0, 48:51]
                    wish = np.abs(TABLE[:, 1] - np.clip(3 * np.arctan2(ball[1], ball[0]), -1, 1)) + 3 * (TABLE[:, 0] < 1) + 3 * TABLE[:, 5] + TABLE[:, 7]
                    pick[0] = np.argmin(wish - TABLE[:, 6] * .1)
            seen.append(x[0])
            moves.append(pick[0])
            match.step(TABLE[pick])
            hits.append(list(match.state.cars.values())[0].ball_touches > 0)
            if match.done or abs(match.state.ball.position[1]) > 5120:
                break
    finally:
        match.close()
    return np.array(seen), np.array(moves), np.array(hits)


def shard(folder, seen, moves, hits, tanks=None):
    """A prepared shard with this one stretch of play. tanks: what each row is told of full tanks, none without it."""
    n = len(seen)
    tanks = np.full(n, -1) if tanks is None else tanks
    left, soon = np.full(n, -1, np.int8), P.SOON[1] + 1
    for k in range(n - 1, -1, -1):
        soon = 0 if hits[k] else soon + 1
        left[k] = soon if soon <= P.SOON[1] else -1
    mixed = np.random.default_rng(0).permutation(n)
    folder.mkdir(parents=True)
    ids = np.zeros((n, 12), np.int16)
    ids[:, 0] = moves
    odds = np.zeros((n, 12), np.float16)
    odds[:, 0] = 1
    for name, values in {"inputs": seen[:, KEPT].astype(np.float16), "moves": ids, "odds": odds, "plans": np.column_stack([tanks, left]).astype(np.int8),
                         "how_good": np.full(n, .8, np.float16), "row": np.arange(n, dtype=np.int32) + 1000, "perspective": np.zeros(n, np.uint8)}.items():
        np.save(folder / f"{name}.npy", values[mixed])
    from loader import _signature
    (folder / "manifest.json").write_text(json.dumps({"signature": _signature(), "rows": n, "replays": [{"start": 0}, {"start": 1000}]}))
    assert set(FILES) <= {"inputs", "moves", "odds"}
    return folder


class TestSight(unittest.TestCase):
    def test_bodies(self):
        """Rows, turned into cars and a ball in the field and seen again, are the same rows."""
        seen = np.concatenate([play(seed, 100)[0] for seed in (1, 2)])
        cars, balls = P.bodies(seen)
        field = P.Field(1, TABLE)
        field.car, field.ball, field.rest = cars[:, 0], balls, seen[:, 65::5] * field.view.cooldown
        again = field.see(np.arange(len(seen)), cars[:, 1])
        shown = [k for k, i in enumerate(KEPT) if i not in UNSEEN and i != 59]
        self.assertLess(np.abs(again - seen[:, KEPT])[:, shown].max(), 2e-3)

    def test_same_as_in_a_match(self):
        """After the same moves the practice field and the match simulator show the bot the same."""
        match, rng = Match(), np.random.default_rng(3)
        random.seed(3)
        match.new_game()
        field = P.Field(1, TABLE)
        shown = [k for k, i in enumerate(KEPT) if i not in UNSEEN and i != 59]
        worst, flags = 0, set()
        try:
            for k in range(150):
                if k % 3 == 0:
                    pick = rng.integers(279, size=2)
                match.step(TABLE[pick])
                engine = match.engine
                (mine, other), arena = [car.get_state() for car in engine._cars.values()], field.arenas[0]
                field.me[0].set_state(mine)
                arena.ball.set_state(engine._arena.ball.get_state())
                for a, b in zip(field.arenas[0].get_boost_pads(), engine._arena.get_boost_pads()):
                    a.set_state(b.get_state())
                field.read([0])
                x = match.observation()
                there = P.bodies(x[:1])[0][:, 1]
                worst = max(worst, np.abs(field.see(np.arange(1), there) - x[:1, KEPT])[:, shown].max())
                flags.update(map(tuple, x[:1, 16:20]))
        finally:
            match.close()
        self.assertLess(worst, 2e-3)
        self.assertGreater(len(flags), 4)  # it has been on the floor, in the air, jumping and flipping


class TestPractice(unittest.TestCase):
    def test_follows_a_recording(self):
        """Of 16 tries one presses what was pressed in the recording. That one is kept, from the start of a moment to its end."""
        same, off, ended = [], [], dict.fromkeys(("to the end", "too far", "ball elsewhere", "stretch over"), 0)
        field = P.Field(P.TRIES, TABLE)
        for seen, moves, hits in itertools.islice((s for s in (play(seed, 120) for seed in range(60)) if s[2].any() and len(s[0]) == 120), 6):
            rng = np.random.default_rng(0)

            def ask(inputs, tanks, draws):
                out = rng.integers(279, size=(len(tanks), draws))
                out[np.unique(tanks, return_index=True)[1], 0] = moves[np.unique(tanks)]
                return out.ravel()

            with tempfile.TemporaryDirectory() as tmp:
                moments = P.Moments(shard(Path(tmp) / "shard_00000", seen, moves, hits, np.arange(120)))  # in the place of the tanks: its number
                practice = P.Practice(moments, field, ask, 1)
                x, pressed, row = (np.concatenate(v) for v in zip(*(practice.go() for _ in range(30))))
                del moments, practice.moments
            same.append(pressed == moves[row])
            off.append((np.abs(x[:, :3] - seen[row, :3]) * [4096, 6000, 2044]).max(1))
            for why, times in practice.ended.items():
                ended[why] += times
        self.assertGreater(len(np.concatenate(same)), 300)
        self.assertGreater(np.concatenate(same).mean(), .7)  # a few moves are as good as another one
        self.assertLess(np.median(np.concatenate(off)), 25)
        self.assertGreater(ended["stretch over"] + ended["to the end"], ended["too far"] + ended["ball elsewhere"])

    def test_lessons(self):
        """Processes simulate, the bot draws, and what comes back are rows as the shards have them. A process that dies isn't missed."""
        import contextlib
        import io
        import torch
        from unittest import mock
        from every_play import tell, unfold
        from main import Model

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            folders = [shard(tmp / f"shard_{k:05d}", *s) for k, s in enumerate(itertools.islice((s for s in (play(seed, 120) for seed in range(40)) if s[2].any()), 2))]
            torch.manual_seed(0)
            weights = Model().state_dict()
            torch.save({"model": weights, "average": weights}, tmp / "bot.pt")
            out = io.StringIO()
            with mock.patch.object(P, "PART", 150), contextlib.redirect_stdout(out):
                seen, moves = P.lessons(tmp / "bot.pt", folders, 400, "cpu", workers=2, moments=2)
            self.assertIn("400 of 400 rows", out.getvalue())
            self.assertEqual((seen.shape, seen.dtype, moves.shape, moves.dtype), ((400, 98), np.float16, (400,), np.int16))
            self.assertTrue(np.isfinite(seen).all() and (moves >= 0).all() and (moves < 279).all())
            full = unfold(torch.from_numpy(seen.astype(np.float32)))
            self.assertTrue(torch.equal(full, tell(full, torch.full((400,), -1), torch.full((400,), -1), air=False)))  # no tank, and not how fast it turns

            class Dying(P.Helper):
                left = 1

                def go(self, part):
                    super().go(part)
                    if Dying.left and len(part):
                        Dying.left -= 1
                        self.process.kill()

            with mock.patch.object(P, "PART", 150), mock.patch.object(P, "Helper", Dying), contextlib.redirect_stdout(out):
                again, _ = P.lessons(tmp / "bot.pt", folders, 400, "cpu", workers=2, moments=2)
            self.assertEqual(len(again), 400)
            self.assertIn("The others do its part", out.getvalue())
            Dying.left = 2
            with mock.patch.object(P, "Helper", Dying), contextlib.redirect_stdout(out), self.assertRaisesRegex(RuntimeError, "want of memory"):
                P.lessons(tmp / "bot.pt", folders, 400, "cpu", workers=1, moments=2)


if __name__ == "__main__":
    unittest.main()
