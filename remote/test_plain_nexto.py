"""New labels for Nexto's own play, with a stand-in for its files, and with the real ones where they are on this computer."""
import contextlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "remote")]

import nexto_bc  # noqa: E402
from every_play import TOP  # noqa: E402
from plain_nexto import JUMP, PlainNexto, answers  # noqa: E402

# It looks at the match in the same way as the real one, here worked out for one thing after the other. Its odds depend on all
# that it sees and on its last move, but not on the order of the things.
FILES = {"agent.py": """
import torch
from rlgym.rocket_league.action_parsers import LookupTableAction

class Actor(torch.nn.Module):
    def forward(self, x):
        q, kv, _ = x
        dice = torch.Generator().manual_seed(0)
        return (q[:, 0] @ torch.randn(32, 90, generator=dice) + torch.sin(kv @ torch.randn(24, 90, generator=dice)).sum(1)) / 3, None

class Agent:
    actor = Actor()
    make_lookup_table = staticmethod(LookupTableAction.make_lookup_table)
""", "encoder.py": """
import numpy as np

def encode_state_v2(state):
    cars = [[c.team_num, *c.physics.position, *c.physics.linear_velocity, *c.physics.forward, *c.physics.up, *c.physics.angular_velocity,
             c.boost_amount / 100, c.is_demoed, c.on_ground, c.has_flip] for c in state.cars.values()]
    return np.concatenate([np.asarray(state.boost_pad_timers) == 0, state.ball.position, state.ball.linear_velocity, state.ball.angular_velocity, *cars])
""", "nexto_obs.py": """
import numpy as np
from rlgym.rocket_league.common_values import BOOST_LOCATIONS

class NextoObsBuilder:
    def __init__(self, tick_skip):
        self._boost_locations = np.array(BOOST_LOCATIONS)
        self._boost_types = self._boost_locations[:, 2] > 72

    def batched_build_obs(self, states):
        return [tuple(np.array(part) for part in zip(*(self.look(s, k) for s in states))) for k in range(2)]

    def look(self, state, k):
        ready, ball, cars = state[:34], state[34:43], state[43:].reshape(2, 20)
        side = np.array([-1, -1, 1]) if cars[k, 0] else np.ones(3)  # orange sees the field turned round
        home, nose, none = cars[k, 1:4], (cars[k, 7:10] * side)[:2], np.zeros(3)
        nose = nose / np.hypot(*nose)

        def row(kinds, vectors, more, turn=True):
            r = np.zeros(24)
            r[kinds] = 1
            for n, (v, size) in enumerate(zip(vectors, (2300, 2300, 1, 1, 5.5))):
                x, y, z = v * side / size
                r[5 + 3 * n:8 + 3 * n] = (x * nose[1] - y * nose[0], x * nose[0] + y * nose[1], z) if turn else (x, y, z)
            r[20:] = more
            return r

        things = [row([0, 1] if c == k else [2], [cars[c, 1:4] - home, *cars[c, 4:16].reshape(4, 3)], cars[c, 16:]) for c in range(2)]
        things.append(row([3], [ball[:3] - home, ball[3:6], none, none, ball[6:]], 0))
        things += [row([4], [place - home], (.12 + .88 * big, there, 0, 0)) for place, big, there in zip(self._boost_locations, self._boost_types, ready)]
        question = row([0, 1], cars[k, 1:16].reshape(5, 3), cars[k, 16:], turn=False)
        return np.concatenate([question, np.zeros(8)])[None], np.array(things), np.zeros(37)

    def add_actions(self, seen, moves):
        for (q, _, _), move in zip(seen, moves):
            q[:, 0, 24:] = move
""", "nexto-model.pt": "", "__init__.py": ""}


def real_one():
    with contextlib.suppress(FileNotFoundError):
        return nexto_bc.find_nexto(None)


def play(nexto, steps, seed=0):
    """A match of this Nexto against itself: what our bot sees in it, Nexto's moves, and its odds with no last move but the jump."""
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    match, x, did, odds = nexto_bc.Match(), [], [], []
    match.new_game()
    still = 0
    for _ in range(steps):
        if match.done:
            match.new_game()
        still = 0 if match.hit else still + 1
        if still == 20:  # the stand-in wouldn't hit the ball at a kick-off, nor at the one after a goal, so it falls on a car
            still = 0
            ball = match.engine._arena.ball.get_state()
            ball.pos = match.engine._arena.get_cars()[0].get_state().pos
            match.engine._arena.ball.set_state(ball)
        rows = match.observation()
        last = np.zeros((2, 8), np.float32)
        last[:, JUMP] = [c.is_jumping for c in match.state.cars.values()]
        seen = nexto.obs.batched_build_obs(nexto.encode(match.state)[None])
        nexto.obs.add_actions(seen, last)
        with torch.inference_mode():
            z, _ = nexto.actor(tuple(torch.from_numpy(np.concatenate(part)).float() for part in zip(*seen)))
        moves = nexto.decide(match.state, match.previous, .95)
        there = match.step(nexto.table[moves])
        x.append(rows[there])
        did.append(moves[there])
        odds.append((z.reshape(2, -1) * np.log(39) / np.log(3)).softmax(-1).numpy()[there])
    match.close()
    return np.concatenate(x).astype(np.float16), np.concatenate(did).astype(np.uint8), np.concatenate(odds)


def digests(folder):
    return {path: nexto_bc.digest(path) for path in sorted(folder.rglob("*")) if path.is_file()}


class TestPlainNexto(unittest.TestCase):
    def whole(self, package):
        """It sees in the rows what Nexto sees in the match, all parts get new labels, and rows that don't fit stop it."""
        for name in [name for name in sys.modules if name.split(".")[0] == "nexto"]:  # the other test's Nexto
            del sys.modules[name]
        sys.path_importer_cache.clear()
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            there = Path(".local/nexto")
            shutil.copytree(package, there)
            nexto, data = PlainNexto(there), Path("data")
            x, did, odds = play(nexto, 1500)
            own = nexto.odds(x, .95)
            self.assertLess(.5 * np.abs(own - odds).sum(1).mean(), .01)
            self.assertGreater((own.argmax(1) == odds.argmax(1)).mean(), .98)
            for a in range(0, len(x) - 250, 250):  # as few as more_nexto.py keeps to check with
                self.assertTrue(nexto.fits(x[a:a + 250], did[a:a + 250], .95)[2])
            waiting = x[:250].copy()
            waiting[:, 59] = 0  # a kick-off that nobody takes
            with self.assertRaisesRegex(RuntimeError, "Too few rows"):
                nexto.fits(waiting, did[:250], .95)
            for name, part, a, b in (("nexto_exact_v3", "train/part_0000", 0, 1200), ("nexto_exact_v3", "validation/part_0000", 1200, 1900), ("nexto_exact_more", "train/part_0000", 1900, None)):
                part = data / name / part
                part.mkdir(parents=True)
                np.save(part / "obs.npy", x[a:b])
                np.save(part / "actions.npy", did[a:b])
                (part / "complete.json").write_text(json.dumps({"rows": len(x[a:b])}))
                np.save(data / name / "action_table.npy", nexto.table)
                (data / name / "manifest.json").write_text(json.dumps(nexto_bc.collection_signature(there, .95)))
            before = digests(data)

            def run():
                return subprocess.run([sys.executable, str(REPO / "remote/plain_nexto.py"), "--workers", "2"], capture_output=True, text=True, encoding="utf-8")

            out = run()
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            self.assertIn(f"New labels for {len(x):,} rows of Nexto's own play, 0 of 3 parts are done", out.stdout)
            self.assertEqual({path: d for path, d in digests(data).items() if path in before}, before)
            for part, a, b in (("nexto_exact_v3/train", 0, 1200), ("nexto_exact_v3/validation", 1200, 1900), ("nexto_exact_more/train", 1900, None)):
                to = answers(data / part / "part_0000")
                self.assertEqual(to, data / "nexto_plain" / part / "part_0000")
                moves, kept = np.load(to / "moves.npy"), np.load(to / "odds.npy")
                self.assertEqual(moves.shape, (len(x[a:b]), TOP))
                np.testing.assert_allclose(kept, np.take_along_axis(own[a:b], moves.astype(int), 1), atol=1e-3)
                np.testing.assert_array_equal(moves[:, 0], own[a:b].argmax(1))
                self.assertTrue((np.diff(kept, axis=1) <= 0).all())
            self.assertIn("New labels for 0 rows of Nexto's own play, 3 of 3 parts are done", run().stdout)
            part = data / "nexto_exact_v3/train/part_0000"  # moves of other rows
            np.save(part / "actions.npy", np.roll(did[:1200], 1))
            shutil.rmtree(data / "nexto_plain/nexto_exact_v3/train")
            out = run()
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("aren't read as they were written", out.stderr)
            self.assertFalse(answers(part).exists())

    def test_stand_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in FILES.items():
                (Path(tmp) / name).write_text(text)
            self.whole(Path(tmp))

    @unittest.skipUnless(real_one(), "Nexto isn't on this computer")
    def test_real_one(self):
        self.whole(real_one())


if __name__ == "__main__":
    unittest.main()
