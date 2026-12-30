"""Tests remote/quick_matches.py: a bot gets there what it gets in a scored match, goals count for the one who scored them, and no match is played twice.

    python remote/test_quick_matches.py
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np
import torch

import clean_shards as C
import quick_matches as Q
from bc_loader import load_action_table
from errand import ErrandNet
from many_matches import Matches
from model.entity import EntityModel


def small_bot(path, seed):
    """A checkpoint of a small network that has learned nothing."""
    torch.manual_seed(seed)
    net = EntityModel(width=64, blocks=(5,), decoder=1).scale_to(torch.from_numpy(Matches(8, seed, load_action_table(), match=True).observe().reshape(-1, 234)))
    torch.save({"model": net.state_dict(), "tanks": ErrandNet.load().state_dict()}, path)
    return path


class Chaser:
    """Drives at the ball with boost, by what a row says. Now and then it does something else, or all games from one kick-off spot would be the same."""

    def __init__(self, table):
        self.moves, self.rng = len(table), np.random.default_rng(0)
        self.drive = np.array([next(i for i, m in enumerate(table) if m[0] == 1 and m[1] == s and m[6] == 1 and m[5] == m[7] == m[4] == 0) for s in (-1, 0, 1)])

    def __call__(self, seen):
        ahead, right = seen[:, 48], seen[:, 49]
        chase = self.drive[(np.sign(right) * (np.abs(np.arctan2(right, ahead)) > .15)).astype(int) + 1]
        return torch.from_numpy(np.where(self.rng.random(len(seen)) < .1, self.rng.integers(self.moves, size=len(seen)), chase))


class Still:
    def __init__(self, table):
        self.move = next(i for i, m in enumerate(table) if not np.any(m))

    def __call__(self, seen):
        return torch.full((len(seen),), self.move)


class QuickMatches(unittest.TestCase):
    def test_as_in_a_scored_match(self):
        """The network of a bot gets the same numbers, trips to full tanks included, and its odds are squared before the draw."""
        table, games, seed = load_action_table(), 64, 3
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = small_bot(Path(tmp) / "bot.pt", 1)
            with mock.patch.dict(C._bots, clear=True):
                usual = C.player("bot" + C.COOL, {"bot": path}, "cpu", seed)
                network = C._bots["bot"].model
            quick = Q.Player(path, games, "cpu", seed)
            got = {"usual": [], "quick": []}
            network.register_forward_pre_hook(lambda _, objects: got["usual"].append(torch.cat(objects, 1)))
            quick.bot.model.register_forward_pre_hook(lambda _, objects: got["quick"].append(torch.cat(objects, 1)))
            sim, trips = Matches(games, 0, table, match=True), 0
            for _ in range(120):
                seen = sim.observe()[:, 0]
                usual.act(seen)
                moves = quick(seen)
                self.assertTrue(torch.equal(got["usual"][-1], got["quick"][-1]))
                trips += int((got["quick"][-1][:, 6:8] != 0).any(1).sum())
                sim.step(np.stack([Chaser(table)(seen), moves], 1))
            self.assertGreater(trips, 50)

            pick = Q.picker(lambda *objects: torch.tensor([[2., 1., 1e-9]]).log().expand(20000, -1), 20000, "cpu")
            self.assertAlmostEqual((pick(torch.zeros(20000, 234)) == 0).float().mean().item(), 4 / 5, delta=.01)

    def test_goals(self):
        """Within 6 seconds of a kick-off only the one that goes for the ball can score against one that stands still, whichever car it drives. Later it hits as many
        into its own goal."""
        table = load_action_table()
        for ours in 0, 1:
            players = [Chaser(table), Still(table)][::1 if ours == 0 else -1]
            goals, early = Q.games_of(players, 64, 5, table, 1500)
            print(f"\n{goals.sum(0)} goals, {early[::2, ours].sum()} and {early[1::2, ours].sum()} early ones", flush=True)
            self.assertEqual(early[:, 1 - ours].sum(), 0)
            for side in 0, 1:
                self.assertGreater(early[side::2, ours].sum(), 1)
            self.assertTrue((early <= goals).all() and early.sum() < goals.sum())

    def test_book(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            files = {name: small_bot(Path(tmp) / f"{name}.pt", k) for k, name in enumerate("ab")}
            book = Q.Book(Path(tmp) / "book.json", files, "cpu", 2, steps=30)
            one, other = book.play([("a", "b"), ("b", "a")], 4)
            self.assertEqual((one[0].shape, one[1].shape, other[0].shape), ((4, 2),) * 3)
            with mock.patch.object(Q, "ProcessPoolExecutor", side_effect=AssertionError("played twice")):
                again = Q.Book(Path(tmp) / "book.json", files, "cpu", 2, steps=30).play([("b", "a"), ("a", "b")], 4)
            np.testing.assert_array_equal(again[1][0], one[0])


if __name__ == "__main__":
    unittest.main()
