"""Run clean_shards.py end to end on a small simulated copy of the PC, on the CPU."""
import itertools
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from test_retrain import TestRetrain, drive, hashes, write_shard


def make_late(raw):
    """Put every body back to where it was 0 to 8 ticks earlier, as a replay shows it."""
    rows, rng = raw.astype(np.float64), np.random.default_rng(2)
    for o in (0, 10, 36):
        rows[:, o:o + 3] -= rows[:, o + 3:o + 6] / 10 * rng.uniform(0, 8, (len(rows), 1)) / 120
    return rows.astype("<f2")


def make_pc(root):
    import torch
    import bc_loader as L
    import loader
    from main import Model
    from v4_targets import build_overlay

    data = root / "RocketPreTrain/data"
    L.init_sim()
    label, meta, side = write_shard(data, make_late(drive(0)))
    row = {"name": side["source_shard"], **{k: side[k] for k in ("rows", "valid_rows", "payload_digest")}}
    build_overlay(loader._prepare_one(data, "gc", 0, loader.BLOCK_ROWS), label, meta, row, "c" * 64, [])
    torch.save({"epoch": 1, "model": Model().state_dict(), "idm_version": "v4"},
               data.parent / "checkpoint_v4_orientfix_1.pt")
    exact = root / "checkpoints/nexto_exact/epoch_001.pt"
    exact.parent.mkdir(parents=True)
    torch.save({"epoch": 1, "model": Model(action_space=90).state_dict(),
                "action_table": torch.from_numpy(L.load_action_table()[:90])}, exact)


class Habit:
    """A bot that always has the same odds: mostly one move, sometimes full throttle and boost."""
    device = "cpu"
    told = False

    def __init__(self, move):
        import torch
        import bc_loader as L

        self.table = L.load_action_table()
        self.odds = torch.full((len(self.table),), -30.)
        for controls, x in (([1, 0, 0, 0, 0, 0, 1, 0], 0.), (move, 2.)):
            self.odds[int(np.abs(self.table - controls).sum(1).argmin())] = x

    def model(self, own, *_):
        return self.odds.expand(len(own), -1)


class TestCleanShards(unittest.TestCase):
    run_job = TestRetrain.run_job

    def test_label_clock(self):
        """Two cars on the floor turn one row after each random input. Labels one row late must read 8 ticks later."""
        import bc_loader as L
        from clean_shards import rows_ahead, steering_clock

        n, rng, table = 4000, np.random.default_rng(0), L.load_action_table()
        wheel, rows = rng.integers(-1, 2, (n, 2)), np.zeros((n, 70), np.float32)
        rows[:, 69] = 1 / 15
        for k, o in enumerate((10, 36)):
            turn = np.r_[0, wheel[:-1, k]] * 2.
            angle = np.cumsum(turn) / 15
            way = np.stack([np.cos(angle), np.sin(angle), 0 * angle], 1)
            rows[:, o:o + 3] = np.cumsum(way, 0) * 1000 / 15 + [0, 0, 17]
            rows[:, o + 3:o + 6], rows[:, o + 8], rows[:, o + 9:o + 12], rows[:, o + 17] = way * 10000, turn * 1000, way, 1
        ids = np.array([np.flatnonzero(table[:, 1] == w)[0] for w in (-1, 0, 1)])[wheel + 1]
        games = {"replays": [{"start": 0, "length": n // 2}, {"start": n // 2, "length": n // 2}]}
        (now, match), (late, _) = (steering_clock(rows, np.roll(ids, k, 0), games, table) for k in (0, 1))
        self.assertAlmostEqual(now - late, 8, delta=1)
        self.assertGreater(match, .6)
        self.assertLess(steering_clock(rows, rng.permutation(ids), games, table)[1], .6)
        self.assertEqual([rows_ahead(c, .9) for c in (1.3, -7, -30)] + [rows_ahead(1.3, .1)], [1, 2, 3, 2])

    def test_kick_off(self):
        """A bot that mostly wants to jump or brake drives on with its wheels down until the ball is near, if told to wait."""
        from clean_shards import CALM, SHARP, STEADY, picking
        from nexto_bc import Match

        jump, brake = [1, 0, 0, 0, 0, 1, 1, 0], [-1, 0, 0, 0, 0, 0, 0, 0]
        for habit, how, wait in itertools.product((jump, brake), (CALM, SHARP, STEADY), (True, False)):
            m, player, near = Match(), picking(Habit(habit), how, 0, wait), np.zeros(2, bool)
            early = later = False
            m.new_game()
            for _ in range(60):
                m.step(player.act(m.observation()))
                place = np.array([car.physics.position for car in m.state.cars.values()])
                near |= m.hit | (np.linalg.norm(place - m.state.ball.position, axis=1) < 1000)
                up = place[:, 2] > 25
                early, later = early or (up & ~near).any(), later or (up & near).any()
            m.close()
            if habit is jump:
                self.assertEqual(early, not wait)
                self.assertTrue(later)
            else:
                self.assertEqual(near.all(), wait)

    def test_lively(self):
        """Steady play jumps less often than the bot's own odds ask for. Lively play jumps when these do, and boosts as often."""
        from bc_loader import load_action_table
        from calm import Calm

        table = load_action_table()
        jumps, odds = table[:, 5] > .5, np.zeros((60, 200, len(table)))
        odds[..., jumps] = .25 / jumps.sum()  # spread over many moves, as people's jumps are
        odds[..., ~jumps] = .75 * np.random.default_rng(0).dirichlet(np.full((~jumps).sum(), .1), (60, 200))
        on, off = np.ones(200, bool), np.zeros(200, bool)

        def play(power, own):
            pick = Calm(table, seed=1)
            sharp = odds ** power / (odds ** power).sum(-1, keepdims=True)
            return np.stack([pick(sharp[t], on, off, off, on & (t == 0), odds[t] if own else None) for t in range(60)])
        plain, steady, lively = play(1, False), play(2, False), play(2, True)
        self.assertLess(steady[..., 5].mean(), .8 * plain[..., 5].mean())
        np.testing.assert_array_equal(lively[..., 5], plain[..., 5])
        self.assertAlmostEqual(lively[..., 6].mean(), plain[..., 6].mean(), delta=.02)
        np.testing.assert_array_equal(play(1, True), plain)

    def test_network_alone(self):
        """No rule of ours changes what the network asks for, such as a jump on the way to a kick-off ball."""
        import clean_shards as C
        from nexto_bc import Match

        m = Match()
        m.new_game()
        with mock.patch.dict(C._bots, {"copy": Habit([1, 0, 0, 0, 0, 1, 0, 0])}):
            for how, jumps in (C.COOL, True), (C.COLDER, True), (C.BOTH, True), (C.SHARP, False):
                self.assertEqual((C.player("copy" + how, {}, "cpu", 0).act(m.observation())[:, 5] > .5).all(), jumps)
        m.close()

    def test_temperature(self):
        """Of two moves with odds of 2 to 1 the likelier comes in 4 of 5 draws at temperature 0.5 and in 10 of 11 at 0.3."""
        import torch
        from clean_shards import COLDER, COOL, picking

        class Unsure(Habit):
            def model(self, own, *_):
                odds = torch.full((len(own), len(self.table)), 1e-9)
                odds[:, 0], odds[:, 1] = 2, 1
                return odds.log()

        bot = Unsure([1, 0, 0, 0, 0, 0, 0, 0])
        for how, share in (COOL, 4 / 5), (COLDER, 2 ** (10 / 3) / (1 + 2 ** (10 / 3))):
            moves = picking(bot, how, 0, False).act(np.zeros((20000, 234), np.float32))
            self.assertAlmostEqual((moves == bot.table[0]).all(1).mean(), share, delta=.01)

    def test_both_views(self):
        """Asked about both views, a bot does in a mirrored situation the mirror image of what it does in the situation itself."""
        import torch
        import clean_shards as C
        from bc_loader import PAD_XY, load_action_table
        from compare_bots import DIMS
        from main import Model
        from model.mirror import BothViews, Mirror

        torch.manual_seed(0)
        mirror, model, x = Mirror(load_action_table(), PAD_XY), Model().eval(), torch.randn(64, 234).split(DIMS, -1)
        pairs = mirror.has_image & (mirror.move[mirror.move] == torch.arange(len(mirror.move)))
        self.assertGreater(pairs.sum(), 200)

        def unlike(ask):
            with torch.inference_mode():
                here, there = ask(*x).log_softmax(-1), ask(*mirror.image(x)).log_softmax(-1)
            return (there[:, pairs] - here[:, mirror.move[pairs]]).abs().max().item()
        self.assertGreater(unlike(model), .01)
        both = BothViews(model, mirror)
        with torch.inference_mode():
            torch.testing.assert_close(both(*mirror.image(x))[:, pairs], both(*x)[:, mirror.move[pairs]])

        # Always asking for a turn to the right means one to the left in the mirror. The move that both views allow comes instead.
        with mock.patch.dict(C._bots, {"copy": Habit([1, 1, 0, 0, 0, 0, 0, 0])}):
            for how, turns in (C.COOL, True), (C.BOTH, False):
                moves = C.player("copy" + how, {}, "cpu", 0).act(np.zeros((50, 234), np.float32))
                self.assertEqual((moves[:, 1] > .5).mean() > .8, turns)
                self.assertEqual((moves[:, 1] == 0).all(), not turns)

    def test_flicks(self):
        """A jump with 4% odds on every decision only comes if the odds add up while the ball lies on the car. A flip follows."""
        import torch
        from calm import CONTACT, HAS_FLIP, HEIGHT, UP
        from clean_shards import FLICKS, LIVELY, STEADY, picking

        class Dribbler(Habit):
            def model(self, own, *_):
                flip = int(np.abs(self.table - [0, 0, -1, 0, 0, 1, 0, 0]).sum(1).argmin())
                odds = torch.full((len(own), len(self.table)), 1e-9)
                odds[:, self.odds.argmax()], odds[:, flip] = 1, torch.where(own[:, CONTACT] > .5, .04, 1.)
                return odds.log()

        bot = Dribbler([1, 0, 0, 0, 0, 0, 0, 0])
        carry = np.zeros((1, 234), np.float32)
        carry[0, [HEIGHT, UP, CONTACT, 50]] = 17 / 2044, 1, 1, 130 / 5120  # car flat on the floor, ball 130 above it, both still
        air = carry.copy()
        air[0, [CONTACT, HAS_FLIP]] = 0, 1
        for how in STEADY, LIVELY, FLICKS:
            player = picking(bot, how, 0, False)
            jumps = [bool(player.act(carry)[0, 5] > .5) for _ in range(30)]
            self.assertEqual(any(jumps), how == FLICKS)
            if how == FLICKS:
                self.assertEqual(jumps.index(True), 17)  # the odds of a jump within 18 decisions are over half
                player = picking(bot, how, 0, False)
                while player.act(carry)[0, 5] < .5:
                    pass
                presses = [player.act(air)[0] for _ in range(4)]
                first = next(k for k, u in enumerate(presses) if u[5] > .5)
                self.assertIn(first, (1, 2))  # the button comes up first
                self.assertLess(presses[first][2], -.45)  # a flip, forwards
        carry[0, 50] = 400 / 5120  # the ball is in the air above the car
        player = picking(bot, FLICKS, 0, False)
        self.assertFalse(any(player.act(carry)[0, 5] > .5 for _ in range(60)))

    def test_recorded_kick_offs(self):
        """From all five starting spots both cars drive a person's run-up to the ball. Then the bot takes over."""
        from clean_shards import KICKS, LIVELY, picking
        from nexto_bc import Match

        np.random.seed(0)
        random.seed(0)
        brakes, spots, m = Habit([-1, 0, 0, 0, 0, 0, 0, 0]), set(), Match()
        for seed, how in zip(range(25), itertools.cycle((KICKS, LIVELY))):
            player = picking(brakes, how, seed, True)
            m.new_game()
            spots.add(tuple((m.observation()[0, :2] * [4096, 6000]).round().tolist()))
            for _ in range(45):
                m.step(player.act(m.observation()))
                if m.hit:
                    break
            self.assertTrue(m.hit)
            if how == KICKS:
                self.assertTrue((player.act(m.observation())[:, 0] < 0).all())
        m.close()
        self.assertEqual(len(spots), 5)

    def check_labels(self, processed):
        """Every bot's labels are those of the right IDM, from the right number of rows later."""
        def labels(pattern):
            t = np.concatenate([np.load(f) for f in sorted(processed.glob(pattern + "/*.targets.npy"))])
            return {(row, view): y for row, view, y in zip(t["row"].tolist(), t["perspective"].tolist(), t["topk_ids"])}

        v4 = next(processed.glob("*/gc/shard_00000.idm-v4")).relative_to(processed).as_posix()
        stored = {"v2": labels(v4.removesuffix(".idm-v4")), "v4": labels(v4)}
        for pattern, version, later in (("cleaned-*/gc/shard_00000.v4-labels", "v4", 2), ("cleaned-*/gc/shard_00000", "v4", 3),
                                        ("cleaned-*/gc/shard_00000.v2-labels", "v2", 2), ("best-plays-*/gc/shard_00000", "v2", 2),
                                        ("best-plays-*/gc/shard_00000.on-time", "v2", 1)):
            found = labels(pattern)
            same = [np.array_equal(y, stored[version][row + later, view]) for (row, view), y in found.items()
                    if (row + later, view) in stored[version]]
            self.assertGreater(len(same), .9 * len(found))
            self.assertGreater(np.mean(same), .98, pattern)  # early button labels move a little more

    def check_average(self, path):
        """The checkpoint holds the last weights and their mean, and a bot plays with the one it is asked to."""
        import torch
        from clean_shards import open_bot

        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(saved["average"].keys(), saved["model"].keys())
        for name, weights in (("shifted", "average"), ("shifted last", "model")):
            plays = open_bot(name, path, "cpu").model.state_dict()
            self.assertTrue(all(torch.equal(plays[k], v) for k, v in saved[weights].items()))
        self.assertFalse(all(torch.equal(v, saved["model"][k]) for k, v in saved["average"].items()))

    def test_sure_of_a_jump(self):
        """A bot that wants nothing but a jump on its way to a kick-off ball drives there, and plays normally after it."""
        import bc_loader as L
        from calm import BALL, CONTACT, HAS_FLIP, HIT
        from clean_shards import FLICKS, LIVELY, STEADY, picking

        sure = Habit([1, 0, -1, 0, 0, 1, 1, 0])
        sure.odds = (sure.odds * 10).where(sure.odds < 2, 300.)
        obs = np.zeros((4, 234), np.float32)
        obs[:, [CONTACT, HAS_FLIP]], obs[:, BALL.start] = 1, .5
        for how in STEADY, LIVELY, FLICKS:
            bot = picking(sure, how, 0, True)
            with np.errstate(all="raise", under="ignore"):
                before = [bot.act(obs) for _ in range(5)]
                obs[:, HIT] = 1
                after = [bot.act(obs) for _ in range(5)]
                obs[:, HIT] = 0
            self.assertTrue((np.stack(before)[..., 0] == 1).all() and (np.stack(before)[..., 5] == 0).all(), how)
            self.assertTrue((np.stack(after)[..., 5] == 1).any(0).all(), how)
        self.assertGreater(L.load_action_table()[sure.odds.argmax(), 5], .5)

    def test_average(self):
        """The mean of the weights follows its formula and leaves the training alone."""
        import torch
        from unittest import mock
        from torch.optim.optimizer import register_optimizer_step_post_hook
        import model.train as T

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(3, 5))

            def forward(self, x):
                return x @ self.w

        def batches(*_, **__):
            draw = torch.Generator().manual_seed(0)
            for _ in range(20):
                ids = torch.randint(5, (8, 1), generator=draw)
                yield mock.Mock(objects=(torch.randn(8, 3, generator=draw),), top1=ids[:, 0], topk_ids=ids,
                                soft_target_probs=torch.ones(8, 1), heat=None, later=None)

        seen, saved = [], {}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(T, "build_obs_loader", batches):
            hook = register_optimizer_step_post_hook(
                lambda opt, *_: seen.append(opt.param_groups[0]["params"][0].detach().clone()))
            for share in (0., .1):
                seen.clear()
                T.Optimise(2, 8, [], Net(), "cpu", checkpoint_prefix=f"{tmp}/{share}", average=share)
                saved[share] = torch.load(f"{tmp}/{share}_2.pt", weights_only=True)
            hook.remove()
        mean = torch.zeros(3, 5)
        for n, w in enumerate(seen, 1):
            mean += (w - mean) / (1 + .1 * n)
        self.assertEqual(len(seen), 40)
        self.assertTrue(torch.allclose(saved[.1]["average"]["w"], mean, atol=1e-6))
        self.assertTrue(torch.equal(saved[.1]["model"]["w"], saved[0.]["model"]["w"]))
        self.assertNotIn("average", saved[0.])

    def test_whole_job(self):
        args = "--device", "cpu", "--shards", "1", "--games", "64", "--steps", "6", "--workers", "2"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "RocketPreTrain"
            make_pc(root)
            before = hashes(root)
            out = self.run_job(root, "clean_shards.py", args)
            self.assertNotIn("Traceback", out)
            for text in ("so a row gets the label from 2 rows later", ": NOT FLIPPED", "Kept ", "Training: shifted, 1 pass",
                         "Training: cleaned, 1 pass", "Training: V2 labels, 1 pass", "Training: best plays, 4 passes",
                         "Training: no spin, 4 passes", "Training: no spin on time, 4 passes", "Training: no spin longer, 16 passes"):
                self.assertIn(text, out)
            self.assertEqual([part.count("goals per game") for part in out.split("=== Summary")[1:]], [38 + 7, 45])
            self.check_labels(root / "RocketPreTrain/data/processed")
            self.check_average(next((root / "RocketPreTrain").glob("checkpoint_v4_shifted_*-mean_1.pt")))
            after = hashes(root)
            self.assertEqual({k: after[k] for k in before}, before)  # nothing old was touched
            # Running it again reuses the finished work.
            again = self.run_job(root, "clean_shards.py", (*args, "--matches", "on time"))
            self.assertNotIn("Training: ", again)
            self.assertEqual(again.split("=== Summary")[-1].count("goals per game"), 12)
            self.assertEqual(hashes(root), after)


del TestRetrain  # its own tests belong to its own file
if __name__ == "__main__":
    unittest.main()
