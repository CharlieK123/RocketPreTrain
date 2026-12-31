"""Many matches at once against nexto_bc.Match, the one that every score comes from: the same inputs and the same physics."""
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np

from bc_loader import load_action_table
from many_matches import Matches
from nexto_bc import Match

WINDOWS = sys.platform == "win32"
UNSEEN = [57, 58, 60, 61, 62]  # clock and score, which this simulator doesn't keep and no bot of ours sees


def same_kick_off(seed):
    match = Match()
    match.new_game()
    match.engine._arena.reset_kickoff(seed)
    match.state = match.engine._get_state()
    return match


def chase(sim, table, ball):
    """Moves that drive at the ball (ball [n] is true) or at the other car with boost, so that there are touches, goals and demolitions."""
    pos, forward, right = sim.car[..., 11:14], sim.car[..., 24:27], sim.car[..., 27:30]
    way = np.where(ball[:, None, None], sim.ball[:, None, :3], pos[:, ::-1]) - pos
    steer = np.sign((way * right).sum(-1)) * (np.abs(np.arctan2((way * right).sum(-1), (way * forward).sum(-1))) > .15)
    drive = {s: next(i for i, m in enumerate(table) if m[0] == 1 and m[1] == s and m[6] == 1 and m[5] == m[7] == m[4] == 0) for s in (-1, 0, 1)}
    return np.vectorize(drive.get)(steer.astype(int))


class ManyMatches(unittest.TestCase):
    def test_as_every_scored_match(self):
        """The same kick-offs and moves for 40 seconds: every input of every row, on the ground, in the air, with boost, touches, pads and demolitions.
        256 games at once, as in quick_matches.py, of which 24 are compared."""
        table, rng, games, steps, seeds = load_action_table(), np.random.default_rng(3), 24, 600, random.Random(5)
        at = np.linspace(0, 255, games).astype(int)
        sim, kick_offs = Matches(256, 5, table, match=True), np.array([seeds.getrandbits(30) for _ in range(256)])[at].tolist()  # those that Matches draws from its seed
        matches, others = [same_kick_off(k) for k in kick_offs], [same_kick_off(k) for k in kick_offs] if WINDOWS else []
        off, seen_rows, drifted, alive, apart = 0, 0, [], np.ones(games, bool), set()
        gone = np.zeros((games, 2), bool)
        met = dict(air=0, touches=0, pads=0, demolished=0, goals=0)
        held = rng.integers(279, size=(256, 2))
        for t in range(steps):
            seen = sim.observe()[at]
            for i in np.flatnonzero(alive):
                want = matches[i].observation()
                want[:, UNSEEN] = seen[i][:, UNSEEN]
                worst = np.abs(want - seen[i]).max()
                if others and i not in apart and np.abs(others[i].observation() - matches[i].observation()).max() > 2e-3:
                    apart.add(i)
                if worst > 2e-3:  # RocketSim for Windows sometimes moves two equal matches apart (docs/handoff/RLGYM.md)
                    drifted.append((t, i, np.argwhere(np.abs(want - seen[i]) > 2e-3)[:8].tolist()))
                    alive[i] = False
                    continue
                off, seen_rows = max(off, worst), seen_rows + 2
            new = rng.random((256, 2)) < .25
            held = np.where(new, rng.integers(279, size=(256, 2)), held)
            held[at[8:]] = np.where(rng.random((256, 2)) < .85, chase(sim, table, np.arange(256) % 2 == 0), held)[at[8:]]
            sim.step(held)
            for i in np.flatnonzero(alive):
                for match in (matches, others) if others else (matches,):
                    match[i].step(table[held[at[i]]])
                if (sum(matches[i].scores) == 1) != (sim.done[at[i]] == 1):
                    drifted.append((t, i, "goal"))
                alive[i] &= sim.done[at[i]] == 0  # the next kick-offs aren't the same ones
            flags = sim.flags[at]
            alive &= ~(gone & (flags[..., 4] == 0)).any(1)  # nor is the place where a demolished car comes back
            gone = flags[..., 4] > 0
            for name, v in dict(air=flags[..., 0] == 0, touches=sim.touched[at], pads=~sim.there[at], demolished=flags[..., 4] > 0).items():
                met[name] += int(v.reshape(games, -1).any(1)[alive].sum())
            met["goals"] += int((sim.done[at] == 1).sum())
        print(f"\n{seen_rows:,} rows, largest difference {off:.1e}, {met}, drifted {drifted}" + (f", two of Match drifted apart in {sorted(map(int, apart))}" if WINDOWS else ""))
        self.assertLessEqual(len(drifted), games // 2 if WINDOWS else 0, drifted)
        self.assertGreater(seen_rows, 10_000)
        self.assertGreater(min(v for name, v in met.items() if name != "goals"), 3)
        self.assertGreater(met["goals"], 0)  # 7 to 9 on Linux, and Windows, where no two runs are the same, once had 3

    def test_ends_of_plays(self):
        """A play without touches is cut off, says what its cars saw last, and goes on with a kick-off. A goal counts for one side."""
        table = load_action_table()
        sim = Matches(3, 1, table, longest=450, idle=5)
        still = next(i for i, m in enumerate(table) if not np.any(m))
        S = sim.S
        ball = S.BallState()
        ball.pos, ball.vel = S.Vec(0, 5100, 300), S.Vec(0, 3000, 0)
        sim.arenas[1].ball.set_state(ball)
        cut, last = sim.step(np.full((3, 2), still))
        self.assertEqual((sim.done.tolist(), sim.scorer.tolist(), sim.reward.tolist()), ([0, 1, 0], [-1, 0, -1], [[0, 0], [1, -1], [0, 0]]))
        self.assertEqual((len(cut), last.shape), (0, (0, 2, 234)))
        for _ in range(3):
            before = sim.observe()
            self.assertEqual(sim.step(np.full((3, 2), still))[0].size, 0)
        cut, last = sim.step(np.full((3, 2), still))
        self.assertEqual((cut.tolist(), last.shape, sim.done.tolist()), ([0, 2], (2, 2, 234), [2, 0, 2]))
        self.assertLess(np.abs(last - before[cut]).max(), .1)
        self.assertEqual(sim.age.tolist(), [0, 4, 0])
        for car in sim.car[0, :, 13]:
            self.assertLess(abs(car - 17), .1)
        with self.assertRaises(ValueError):
            sim.step(np.full((3, 2), 279))


if __name__ == "__main__":
    unittest.main(verbosity=2)
