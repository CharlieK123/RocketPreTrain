"""Many matches at once against nexto_bc.Match, the one that every score comes from: the same inputs and the same physics."""
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np

from rlgym.rocket_league.state_mutators import KickoffMutator

from bc_loader import load_action_table
from many_matches import Matches
from nexto_bc import Match

WINDOWS = sys.platform == "win32"
UNSEEN = [57, 58, 60, 61, 62]  # clock and score, which this simulator doesn't keep and no bot of ours sees


def drawn(sim, i):
    """RLGym draws its next kick-off from the same spots as in game i."""
    spot = np.abs(KickoffMutator.SPAWN_BLUE_POS[:, :2] - sim.car[i, 0, 11:13]).sum(1).argmin()
    return mock.patch("random.shuffle", lambda order: order.insert(0, order.pop(spot)))


def rows_of(match, sim, i):
    """What both cars see in this match and in game i, [2, 234] each."""
    usual, ours = match.observation(), sim.observe([i])[0]
    usual[:, UNSEEN] = ours[:, UNSEEN]
    return usual, ours


def same_bits(match, sim, i):
    """RLGym works out how the cars stand by another formula, 1e-8 off, and each hit makes that larger. After this they stand the same to the last bit."""
    for car, of_sim in zip(match.engine._cars.values(), sim.cars[2 * i:2 * i + 2]):
        state = car.get_state()
        state.rot_mat = of_sim.get_state().rot_mat
        car.set_state(state)
    match.state = match.engine._get_state()


def chase(sim, table, ball):
    """Moves that drive at the ball (ball [n] is true) or at the other car with boost, so that there are touches, goals and demolitions."""
    pos, forward, right = sim.car[..., 11:14], sim.car[..., 24:27], sim.car[..., 27:30]
    way = np.where(ball[:, None, None], sim.ball[:, None, :3], pos[:, ::-1]) - pos
    steer = np.sign((way * right).sum(-1)) * (np.abs(np.arctan2((way * right).sum(-1), (way * forward).sum(-1))) > .15)
    drive = {s: next(i for i, m in enumerate(table) if m[0] == 1 and m[1] == s and m[6] == 1 and m[5] == m[7] == m[4] == 0) for s in (-1, 0, 1)}
    return np.vectorize(drive.get)(steer.astype(int))


def shoot(sim, i):
    """Blue scores in game i with the next decision."""
    ball = sim.S.BallState()
    ball.pos, ball.vel = sim.S.Vec(0, 5100, 300), sim.S.Vec(0, 3000, 0)
    sim.arenas[i].ball.set_state(ball)


class ManyMatches(unittest.TestCase):
    def test_as_every_scored_match(self):
        """The same moves for 40 seconds: every input of every row, on the ground, in the air, with boost, touches, pads and demolitions, from the first row of
        each kick-off on, also those after goals. 256 games at once, as in quick_matches.py, of which 24 are compared."""
        table, rng, games, steps = load_action_table(), np.random.default_rng(3), 24, 600
        at = np.linspace(0, 255, games).astype(int)
        sim = Matches(256, 5, table, match=True)
        matches, others = [Match() for _ in at], [Match() for _ in at] if WINDOWS else []
        for i, match in [*enumerate(matches), *enumerate(others)]:
            with drawn(sim, at[i]):
                match.new_game()
            same_bits(match, sim, at[i])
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
            goal, flags = sim.done[at] == 1, sim.flags[at]
            for i in np.flatnonzero(alive):
                both = [some[i] for some in (matches, others) if some]
                with drawn(sim, at[i]):  # after a goal both go on from the same kick-off
                    for match in both:
                        match.step(table[held[at[i]]])
                if (sum(matches[i].scores) == 1) != goal[i]:
                    drifted.append((t, i, "goal"))
                    alive[i] = False
                elif goal[i]:
                    for match in both:
                        match.scores = [0, 0]
                        same_bits(match, sim, at[i])
            alive &= goal | ~(gone & (flags[..., 4] == 0)).any(1)  # a demolished car comes back in another place
            gone = flags[..., 4] > 0
            for name, v in dict(air=flags[..., 0] == 0, touches=sim.touched[at], pads=~sim.there[at], demolished=flags[..., 4] > 0).items():
                met[name] += int(v.reshape(games, -1).any(1)[alive].sum())
            met["goals"] += int((goal & alive).sum())
        print(f"\n{seen_rows:,} rows, largest difference {off:.1e}, {met}, drifted {drifted}" + (f", two of Match drifted apart in {sorted(map(int, apart))}" if WINDOWS else ""))
        self.assertLessEqual(len(drifted), games // 2 if WINDOWS else 0, drifted)
        self.assertGreater(seen_rows, 10_000)
        self.assertGreater(min(v for name, v in met.items() if name != "goals"), 3)
        self.assertGreater(met["goals"], 0)  # 7 to 9 on Linux, and Windows, where no two runs are the same, once had 3

    def test_kick_offs(self):
        """At all five spots, at the beginning and after a goal in the middle of a match, both cars see what they would in a scored match, and the same moves lead to the
        same in the next second. In job 055 the first row said that all wheels are in the air, and who minds that less won."""
        table, games, rng = load_action_table(), 48, np.random.default_rng(1)

        def far(**more):
            """For the first kick-off and one after a goal: how far the first rows are off by input, and how far the later ones are at most."""
            sim, out = Matches(games, 2, table, match=True, **more), []
            for _ in range(2):
                self.assertEqual(len(np.unique(sim.car[:, 0, 11:13].round(), axis=0)), 5)
                matches, first, later = [Match() for _ in range(games)], [], []
                for i, match in enumerate(matches):
                    with drawn(sim, i):
                        match.new_game()
                    first.append(np.abs(np.subtract(*rows_of(match, sim, i))))
                    same_bits(match, sim, i)
                for _ in range(15):
                    moves = rng.integers(279, size=(games, 2))
                    sim.step(moves)
                    for i, match in enumerate(matches):
                        match.step(table[moves[i]])
                        later.append(np.abs(np.subtract(*rows_of(match, sim, i))).max())
                out.append((np.max(first, (0, 1)), max(later)))
                for i in range(games):
                    shoot(sim, i)
                sim.step(rng.integers(279, size=(games, 2)))
                self.assertTrue((sim.done == 1).all())
            return out
        for first, later in far():
            self.assertLess(first.max(), 1e-5)
            self.assertLess(later, 1e-4)
        for first, later in far(lifted=True):  # as the small PPO tests began
            self.assertEqual(np.flatnonzero(first > 1e-3).tolist(), [16, 17, 42, 43])

    def test_ends_of_plays(self):
        """A play without touches is cut off, says what its cars saw last, and goes on with a kick-off. A goal counts for one side."""
        table = load_action_table()
        sim = Matches(3, 1, table, longest=450, idle=5)
        still = next(i for i, m in enumerate(table) if not np.any(m))
        shoot(sim, 1)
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
