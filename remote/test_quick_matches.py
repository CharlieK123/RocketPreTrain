"""Tests remote/quick_matches.py: a bot gets there what it gets in a scored match, both bots have dice of their own, goals count for the one who scored them, and no
match is played twice. And what has to be found out before matches count: kernels that pick other moves than PyTorch are refused, and so are other results.

    python remote/test_quick_matches.py
"""
import contextlib
import io
import re
import shutil
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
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
from model.card import Look
from model.entity import EntityModel

EMULATED = unittest.skipUnless(shutil.which("g++") and sys.platform == "linux", "needs g++")  # the kernels, built for the processor (test_card.py)


def small_bot(path, seed, **kind):
    """A checkpoint of a small network that has learned nothing, but likes some moves better wherever it is, and some only here and there."""
    torch.manual_seed(seed)
    rows = torch.from_numpy(Matches(8, seed, load_action_table(), match=True).observe().reshape(-1, 234))
    net = EntityModel(width=128, blocks=(5,), decoder=1, **kind).scale_to(rows)
    with torch.no_grad():
        for w in net.parameters():
            w += .03 * torch.randn_like(w)
        out = net.policy.fc2
        out.weight *= .5 / (net(*rows.split(Q.compare_bots.DIMS, -1)) - out.bias).std(1).mean()
        out.bias.copy_(1.3 * torch.randn_like(out.bias))
    torch.save({"model": net.state_dict(), "tanks": ErrandNet.load().state_dict()}, path)
    return path


def emulated(look=Look, **more):
    """In place of `picker`, as if the processor were a graphics card. look: a kind of Look, that of the recorded kernels."""
    plain = Q.picker

    def picker(net, cars, device, way=Q.RECORDED, seed=67):
        if way == Q.PLAIN or hasattr(net, "learned"):
            return plain(net, cars, device, Q.PLAIN, seed)
        return (look if way == Q.RECORDED else Look)(net, cars, Q.HEAT, half=torch.float16, **{"seed": seed, **more})
    return picker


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

    def own_dice(self, picker, way):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, mock.patch.object(Q, "picker", picker):
            path = small_bot(Path(tmp) / "bot.pt", 1)
            seen = Matches(64, 1, load_action_table(), match=True).observe()[:, 0]
            drawn = [[player(seen).clone() for player in Q.set_up([path, path], 64, "cpu", seed, way)] for seed in (5, 6, 5)]
        (one, other), (later, _), again = drawn
        for a, b in (one, other), (one, later), (other, later):
            self.assertGreater((a != b).sum(), 10)
        for a, b in zip(drawn[0], again):
            self.assertTrue(torch.equal(a, b))

    def test_own_dice(self):
        """From the same odds both bots of a match draw other moves, and so does the same bot in another match."""
        self.own_dice(Q.picker, Q.PLAIN)

    @EMULATED
    def test_own_dice_on_our_kernels(self):
        import test_card
        with mock.patch("model.card.Card", test_card.Processor):
            self.own_dice(emulated(), Q.RECORDED)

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
            book.way = Q.PLAIN
            book.play([("a", "b")], 4)
            self.assertEqual(sorted(key.split(" | ")[-1] for key in book.played), [Q.PLAIN, Q.RECORDED, Q.RECORDED])


class Luck(unittest.TestCase):
    """What `draws` and `lucky` say about moves whose odds are known."""

    def judged(self, how):
        """how: gets the odds of 256 games, their last moves and the other bot's, and draws the moves."""
        dice, sums = torch.Generator().manual_seed(0), 0
        odds = (2 * torch.randn(256, 279, generator=dice, dtype=torch.float64)).softmax(1)
        before = other = torch.zeros(256, dtype=torch.int64)
        for _ in range(300):
            odds = (odds.log() + .3 * torch.randn(256, 279, generator=dice)).softmax(1)
            moves, other = how(odds, before, other, dice), torch.multinomial(odds, 1, generator=dice)[:, 0]
            sums = sums + Q.draws(odds, moves, before, other)
            before = moves
        found = Q.lucky(sums).tolist()
        print("\n" + ", ".join(f"{what} {luck:+.1f}" for what, luck in zip(Q.ALIKE, found)), flush=True)
        return [what for what, luck in zip(Q.ALIKE, found) if not abs(luck) < Q.LUCK]

    def test_fair(self):
        self.assertEqual(self.judged(lambda odds, before, other, dice: torch.multinomial(odds, 1, generator=dice)[:, 0]), [])

    def test_unfair(self):
        def some(odds, dice, also):
            """Draws, but one time in ten something else."""
            return torch.where(torch.rand(256, generator=dice) < .1, also, torch.multinomial(odds, 1, generator=dice)[:, 0])
        self.assertIn("as last", self.judged(lambda odds, before, other, dice: some(odds, dice, before)))
        self.assertIn("as next", self.judged(lambda odds, before, other, dice: (moves := some(odds, dice, 0)).where(torch.rand(256, generator=dice) > .1, moves.roll(-1))))
        self.assertIn("one move", self.judged(lambda odds, before, other, dice: some(odds, dice, 278)))
        self.assertIn("likely", self.judged(lambda odds, before, other, dice: some(odds, dice, odds.argmax(1))))
        self.assertIn("likely", self.judged(lambda odds, before, other, dice: torch.multinomial(odds ** .9, 1, generator=dice)[:, 0]))


class OtherResults(unittest.TestCase):
    """What `far_off` says about matches that were played before."""

    def test_gaps(self):
        for what, fits, gaps in (("as before", True, [.1, -.2, .3, 0]), ("large ones that cancel, as in job 055", False, [1.17, -.57, -1.14]), ("one large one", False, [1.2, 0, 0, 0, 0]),
                                 ("many that aren't small", False, [.6, -.6] * 7), ("the same, but few", True, [.6, -.6]), ("not a number", False, [.1, float("nan")])):
            far, found = Q.far_off([(-.5, -.5 + gap, .27) for gap in gaps])
            self.assertEqual(bool(found), fits, what)
            np.testing.assert_allclose(far, np.array(gaps) / .27)
        self.assertTrue(Q.far_off([(0, 0, 0)])[1])  # bots that never score

    def test_chance(self):
        """Matches that only chance makes different are hardly ever refused."""
        rng = np.random.default_rng(0)
        for n in 4, 14:
            refused = np.mean([not Q.far_off([(0, gap, 1) for gap in rng.normal(size=n)])[1] for _ in range(20000)])
            print(f"\n{n} matches: {refused:.2%} refused", flush=True)
            self.assertLess(refused, .003)


class Late(Look):
    """Works with the rows of the look before."""

    def __call__(self, rows):
        out = super().__call__(getattr(self, "before", rows))
        self.before = rows.clone()
        return out


class Stuck(Look):
    """Its dice always fall the same way."""

    def __call__(self, rows):
        self.luck[0] = 0
        return super().__call__(rows)


class Softer(Look):
    """Doesn't draw from the odds that it says."""

    def __call__(self, rows):
        super().__call__(rows)
        self.move.copy_(torch.multinomial(self.odds ** .5, 1)[:, 0])
        return self.move[:len(rows)]


class Early(Look):
    """The moves are read before it's done."""

    def __call__(self, rows):
        before = self.move.clone()
        super().__call__(rows)
        return before


@EMULATED
class Proof(unittest.TestCase):
    """`proven` with kernels on the processor in a real match, sound ones and broken ones."""

    def ways(self, *how, **more):
        import test_card
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.redirect_stdout(io.StringIO()) as out, mock.patch("model.card.Card", test_card.Processor), \
                mock.patch.object(Q, "picker", emulated(*how, **more)), mock.patch.object(Q, "ProcessPoolExecutor", lambda *_: ThreadPoolExecutor(1)):
            bots = {"one": small_bot(Path(tmp) / "one.pt", 1), "with a learned token": small_bot(Path(tmp) / "other.pt", 2, action=True), "the same": small_bot(Path(tmp) / "same.pt", 1)}
            found = Q.proven(bots, 32, 1, 16, "cpu")
        print(f"\n{self.id().split('.')[-1]}\n{out.getvalue()}", flush=True)
        self.assertRegex(out.getvalue(), "with a learned token +has no kernels")
        others = r"KL in other ways: the same \S+e-0[56], sums in float32 \S+e-0[56], room for 1,024 rows \S+e-0[56], bfloat16 \S+e-0[34], float32 -?\S+e-(0[89]|1\d)$"
        self.assertEqual(bool(re.search(others, out.getvalue(), re.M)), len(found) < 2)
        return found

    def test_sound(self):
        self.assertEqual(self.ways(), [Q.RECORDED, Q.SINGLY])

    def test_late(self):
        self.assertEqual(self.ways(Late), [Q.SINGLY])

    def test_stuck(self):
        self.assertEqual(self.ways(Stuck), [Q.SINGLY])

    def test_softer(self):
        self.assertEqual(self.ways(Softer), [Q.SINGLY])

    def test_early(self):
        self.assertEqual(self.ways(Early), [Q.SINGLY])

    def test_same_dice(self):
        """Both bots of a match with one seed."""
        self.assertEqual(self.ways(seed=67), [])


if __name__ == "__main__":
    unittest.main()
