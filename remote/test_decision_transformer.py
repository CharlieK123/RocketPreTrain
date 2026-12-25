"""Run decision_transformer.py end to end on a small simulated copy of the PC, on the CPU, and check its network and batches."""
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from test_clean_shards import make_pc
from test_more_shards import finish_first_job, rows_of
from test_retrain import FRAMES, TestRetrain, hashes

import decision_transformer as D


def played(rows, seed=0):
    """Two cars that do random things for so many rows of a match, the ball rolling at one of them: [rows, 2, 234]."""
    from nexto_bc import Match

    rng, m, seen = np.random.default_rng(seed), Match(), []
    m.new_game()
    for t in range(rows):
        if t % 4 == 0:
            moves = np.c_[np.ones(2), rng.integers(-1, 2, (2, 4)), rng.integers(0, 2, (2, 3))].astype(np.float32)
        seen.append(m.observation().copy())
        m.step(moves)
    m.close()
    return np.stack(seen)


class TestDecisionTransformer(unittest.TestCase):
    run_job = TestRetrain.run_job

    def test_network(self):
        """It knows the past and not the future, doesn't see its own car's past, and plays what it learned."""
        import torch
        from loader import OBJ_LENGTHS
        from model.history import History

        torch.manual_seed(0)
        x = torch.from_numpy(played(60)).float().transpose(0, 1).contiguous()  # [2 cars, 60 rows, 234]
        for own in (False, True):
            net = History(64, 32, 2, back=16, own=own, heads=2).scale_to(x.flatten(0, 1)).eval()
            torch.nn.init.normal_(net.join.weight)

            def learns(rows, stretch=torch.zeros(2, 60)):
                with torch.no_grad():
                    return net(*rows.flatten(0, 1).split(OBJ_LENGTHS, 1), stretch).view(2, 60, -1)

            plain = learns(x)

            def reaches(changed, stretch=torch.zeros(2, 60)):
                """The first and the last row whose answer a change shows in."""
                rows = torch.nonzero((learns(changed, stretch) - plain).abs().amax((0, 2)) > 1e-5)[:, 0].tolist()
                return rows[0], rows[-1]

            other = x.clone()
            other[:, 20, 48:51] += .1  # the ball was somewhere else
            first, last = reaches(other)
            self.assertEqual(first, 20)
            self.assertTrue(40 < last <= 50)  # 15 rows further in each block
            gap = torch.zeros(2, 60)
            gap[:, 20:] = 1
            first, last = reaches(x, gap)
            self.assertEqual(first, 20)
            self.assertTrue(40 < last < 50)
            turning = x.clone()
            turning[:, 20, 6:9] += .1
            first, last = reaches(turning)
            self.assertEqual(first, 20)
            self.assertEqual(last > 20, own)

            plays = net.for_a_match()
            answers = torch.stack([plays(*x[:, t].split(OBJ_LENGTHS, 1)) for t in range(60)], 1)
            self.assertLess((answers - plain).abs().max(), 1e-3)
            again = torch.stack([plays(*x[:, t].split(OBJ_LENGTHS, 1)) for t in range(60)], 1)  # the next kick-off
            self.assertLess((again - plain).abs().max(), 1e-3)

    def test_cut(self):
        stretch = np.repeat(np.arange(6), [5, 70, 1, 33, 200, 40])
        rows = D.cut(stretch, 32, np.random.default_rng(0))
        self.assertGreater(rows.size, len(stretch) - 64)
        self.assertEqual(len(set(rows.ravel().tolist())), rows.size)
        inside = stretch[rows[:, 1:]] == stretch[rows[:, :-1]]
        self.assertTrue((np.diff(rows, axis=1)[inside] == 1).all())
        self.assertGreater(inside.mean(), .9)

    def check_batches(self, folder, shard):
        """The batches hold every play with its own moves, in the order it was played, half of them in the mirror."""
        import torch
        from bc_loader import PAD_XY, load_action_table
        from every_play import HOW_GOOD
        from model.mirror import Mirror

        x, _ = rows_of(shard)
        moves, good, row, view = (np.load(folder / f"{name}.npy") for name in ("moves", "how_good", "row", "perspective"))
        mirror = Mirror(load_action_table(), PAD_XY, "cpu")
        plain = [tuple(v) for v in x[:, :6].astype(np.float32).tolist()]  # where the own car is and how fast
        times = Counter(plain)
        where = {v: k for k, v in enumerate(plain) if times[v] == 1}
        batches = list(D.Games([folder], device="cpu")(0))
        z, ids, odds = (torch.cat(v) for v in zip(*((torch.cat(b.objects[:5], 1), b.topk_ids, b.soft_target_probs) for b in batches)))
        stretch = torch.cat([b.objects[5] for b in batches]).flatten()
        self.assertGreater(len(z), .98 * len(x))
        self.assertTrue(torch.allclose(odds.sum(1)[odds.sum(1) > 0], torch.ones(1), atol=1e-3))
        self.assertTrue(torch.equal(torch.cat([b.top1 for b in batches]), ids.gather(1, odds.argmax(1, keepdim=True))[:, 0]))

        seen = np.zeros(len(z), int)
        for flipped in (False, True):
            rows = torch.cat(mirror.image(z.split([26, 22, 9, 7, 170], 1)), 1) if flipped else z
            k = np.array([where.get(tuple(v), -1) for v in rows[:, :6].tolist()])
            seen += k >= 0
            at, k = np.flatnonzero(k >= 0), k[k >= 0]
            self.assertTrue(.4 < len(k) / len(z) < .6)
            wanted = torch.from_numpy(moves[k]).long()
            self.assertTrue(torch.equal(ids[at], mirror.move[wanted] if flipped else wanted))
            self.assertTrue(np.array_equal(z[at, HOW_GOOD].numpy(), good[k].astype(np.float32)))
            next_one = (np.diff(at) == 1) & (stretch[at[1:]] == stretch[at[:-1]]).numpy() & (at[1:] % D.PIECE > 0)
            self.assertGreater(next_one.mean(), .8)
            self.assertTrue((np.diff(row[k])[next_one] == 1).all() and (np.diff(view[k].astype(int))[next_one] == 0).all())
            self.assertTrue((row[k][1:][next_one] % FRAMES > 0).all())
        self.assertGreater((seen == 1).mean(), .9)

    def test_whole_job(self):
        import torch
        from clean_shards import open_bot
        from model.history import History

        args = "--device cpu --shards 1 --passes 2 --games 64 --steps 6 --workers 2 --reserve 0".split()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "RocketPreTrain"
            make_pc(root)
            data = root / "RocketPreTrain/data"
            full, _ = finish_first_job(data)
            before = hashes(root)
            out = self.run_job(root, "decision_transformer.py", args)
            self.assertNotIn("Traceback", out)
            for name in (D.BOT, D.TWIN):
                self.assertRegex(out, f"Training: {name}, {full.rows:,} rows, 2 passes")
            self.assertEqual(out.split("=== Summary")[-1].count("goals per game"), sum(len(ways) for _, ways in D.MATCHES))
            after = hashes(root)
            self.assertEqual({k: after[k] for k in before}, before)  # nothing old was touched
            self.assertEqual({p.name for p in after.keys() - before.keys() if "processed" not in p.parts},
                             {f"checkpoint_v4_{name}_1-lead1-back16-mean_{n}.pt" for name in ("decision-transformer", "decision-twin") for n in (1, 2)})
            self.check_batches(data / "processed/every-play-v2-lead1/gc/shard_00000", full)

            bots = {name: open_bot(name, next(data.parent.glob(f"checkpoint_v4_{name.replace(' ', '-')}*_2.pt")), "cpu") for name in (D.BOT, D.TWIN)}
            self.assertIsInstance(bots[D.BOT].model, History)
            self.assertGreater(bots[D.BOT].model.join.weight.abs().max(), 0)
            for bot in bots.values():
                self.assertTrue(bot.told and bot.plans and bot.good == .75)
            # Running it again reuses the finished work.
            again = self.run_job(root, "decision_transformer.py", args)
            self.assertNotIn("Training: ", again)
            self.assertEqual(hashes(root), after)


del TestRetrain  # its own tests belong to its own file
if __name__ == "__main__":
    unittest.main()
