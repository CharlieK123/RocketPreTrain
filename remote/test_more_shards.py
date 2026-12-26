"""Run more_shards.py end to end on a small simulated copy of the PC, on the CPU, with a folder instead of Backblaze."""
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from test_clean_shards import make_late, make_pc
from test_retrain import FRAMES, REPO, drive, hashes, write_shard

KEYS = "004fake0key0id", "K004fake/secret"
B2SDK = '''
import os
import shutil
from pathlib import Path


class File:
    def __init__(self, path):
        self.path, self.size = path, path.stat().st_size
        self.file_name = path.relative_to(os.environ["FAKE_B2"]).as_posix()

    def save_to(self, target):
        shutil.copyfile(self.path, target)


class Bucket:
    def ls(self, folder):
        return [(File(p), None) for p in sorted(Path(os.environ["FAKE_B2"], folder).iterdir())]

    def download_file_by_name(self, name):
        return File(Path(os.environ["FAKE_B2"], name))


class InMemoryAccountInfo:
    pass


class B2Api:
    def __init__(self, info):
        pass

    def authorize_account(self, realm, key_id, key):
        if (key_id, key) != %r:
            raise ValueError(f"no such key {key_id} {key}")

    def get_bucket_by_name(self, name):
        return Bucket()
''' % (KEYS,)


def finish_first_job(data):
    """What clean_shards.py leaves behind for this job, and the full shard it came from."""
    import torch
    import clean_shards as C
    from loader import open_prepared
    from main import Model
    from v4_targets import _load_ready

    base, cleaned = _load_ready(open_prepared("gc", 0, data)), data / "processed/cleaned-cccccccc-lead21/gc"
    with ProcessPoolExecutor(2, multiprocessing.get_context("spawn")) as pool:
        C.build_shard(pool, base, data, 0, cleaned, "c" * 64, {"v4": 2, "v2": 1})
    v2 = C.with_labels(base, cleaned / "shard_00000.v2-labels")
    best = C.best_plays([v2], data / "processed/best-plays-v2-lead21/gc", "cpu")[0]
    weights = Model().state_dict()
    torch.save({"epoch": 1, "model": weights, "average": weights, "idm_version": "v4"},
               data.parent / "checkpoint_v4_no-spin-on-time_cccc-lead21-mean_4.pt")
    return base, C.a_row_earlier(best, v2, 1)


def collect_nexto(folder, shard):
    """What nexto_bc.py collects: rows, and moves of its own table, whose order is another one. Of the second collection one part didn't finish."""
    from rlgym.rocket_league.action_parsers import LookupTableAction

    rng, x = np.random.default_rng(3), rows_of(shard)[0][:5000]
    table = rng.permutation(np.array(LookupTableAction.make_lookup_table(), np.float32))
    for name, done in (("nexto_exact_v3", True), ("nexto_exact_more", False)):
        for k in range(2):
            part = folder / name / f"train/part_{k:04d}"
            part.mkdir(parents=True)
            np.save(part / "obs.npy", x)
            np.save(part / "actions.npy", rng.integers(0, 90, len(x), np.uint8))
            if done or not k:
                (part / "complete.json").write_text("{}")
        np.save(folder / name / "action_table.npy", table)
    return x, table


def torch_rows(x):
    import torch
    return torch.from_numpy(x.astype(np.float32))


def rows_of(shard):
    from pick_plays import blocks_of
    return [np.concatenate(x) for x in zip(*blocks_of(shard))]


class TestMoreShards(unittest.TestCase):
    def check_plays(self, folder, full, picked):
        """Every play of a shard is kept as it was. Its best quarter is what the first job picked, with the same labels."""
        import errand
        import touch
        from every_play import HOW_GOOD, TOP, Plays, unfold
        from model.mirror import Mirror
        from bc_loader import PAD_XY, load_action_table

        every, best, plain, ungraded = (Plays([folder / full.path.name], *how, device="cpu") for how in (
            (False, True, True), (True,), (True, False), (False,)))
        (x, y), (_, labels) = rows_of(full), rows_of(picked)
        inputs, moves, odds, tank, span, good = (np.concatenate(v) for v in zip(*(every.read(*part) for part in every.parts)))
        same = unfold(torch_rows(inputs)).numpy()
        self.assertEqual(len(same), len(x))
        self.assertLess(np.abs(same - x).max(), .003)
        for name in "row", "perspective":  # with these a game can be put back in order
            self.assertTrue(np.array_equal(np.load(folder / full.path.name / f"{name}.npy"), y[name]))
        about = json.loads((folder / full.path.name / "manifest.json").read_text())
        self.assertEqual([game["start"] for game in about["replays"]], [FRAMES * k for k in range(len(about["replays"]))])

        key, wanted = (t["row"] * 2 + t["perspective"] for t in (y, labels))
        order = key.argsort()
        at = order[np.searchsorted(key, wanted, sorter=order)]
        self.assertTrue(np.array_equal(key[at], wanted))
        later = labels["row"] % FRAMES > 0  # the first job gives a game's first row the second one's label
        self.assertGreater(later.mean(), .95)
        likeliest = np.argsort(-labels["topk_probs"], 1, kind="stable")[:, :TOP]
        for ours, theirs in ((moves, "topk_ids"), (odds, "topk_probs")):
            theirs = np.take_along_axis(labels[theirs], likeliest, 1).astype(ours.dtype)
            self.assertTrue(np.array_equal(ours[at][later], theirs[later]))
        self.assertGreater((good[at] > .5).mean(), .99)
        self.assertLess(abs(best.rows - len(wanted)), 41)

        # Of all rows some have a pick-up or a touch ahead. The batches say so in place of clock, score and, with the
        # wheels down, the bot's own turning. All plays also say how good they were, if they should. The mirror leaves
        # that and the touches alone.
        self.assertTrue(.01 < (tank >= 0).mean() < .2 and .002 < (span >= 0).mean() < .6)
        mirror, places = Mirror(load_action_table(), PAD_XY), [tuple(v) for v in inputs[:, :6].tolist()]
        times = Counter(places)  # two kick-offs can begin alike, those rows are left out
        where = {v: k for k, v in enumerate(places) if times[v] == 1}
        for plays in every, best, plain, ungraded:
            batches = list(plays(1))
            self.assertEqual(sum(len(b.top1) for b in batches), plays.rows)
            z = np.concatenate([np.concatenate(b.objects, 1) for b in batches])
            ids = np.concatenate([b.topk_ids for b in batches])
            k = np.array([where.get(tuple(v), -1) for v in z[:, :6].tolist()])
            z, ids, k = (v[k >= 0] for v in (z, ids, k))
            self.assertGreater(len(k), .99 * plays.rows)
            self.assertEqual(len(set(k)), len(k))
            theirs = [*errand.FREE, *touch.INPUTS, touch.KICK_OFF]
            self.assertTrue(np.array_equal(np.delete(z, theirs, 1), np.delete(same[k], theirs, 1)))
            self.assertTrue(np.array_equal(ids, moves[k]))
            down, told = z[:, 16] > .5, plays is not plain
            self.assertTrue(.05 < down.mean() < .95)
            self.assertTrue(np.array_equal((z[down][:, errand.FREE] != 0).any(1), told & (tank[k][down] >= 0)))
            self.assertTrue(np.array_equal(z[~down][:, errand.FREE], same[k][~down][:, errand.FREE]))
            self.assertTrue(np.array_equal(z[:, touch.INPUTS], told & (span[k][:, None] == np.arange(5))))
            self.assertTrue(np.array_equal(z[:, HOW_GOOD], good[k] if plays is every else 0 * good[k]))
            env = batches[0].objects[3]
            self.assertTrue(np.array_equal(mirror.image(batches[0].objects)[3], env))
        self.assertFalse(np.array_equal(*(np.concatenate([b.top1 for b in every(epoch)]) for epoch in (0, 1))))

    def run_job(self, root, *args, keys=KEYS, code=0):
        env = {k: v for k, v in os.environ.items() if not k.startswith("B2_")}
        env |= {"PYTHONPATH": os.pathsep.join((str(REPO), str(root.parent / "sdk"))), "PYTHONUTF8": "1",
                "FAKE_B2": str(root.parent / "b2")}
        small = ("--ten 1 --ten-passes 1 --fewest 2 --passes 2 --plans .002 --games 64 --steps 6 "
                 "--workers 2 --patience 0 --reserve 0 --device cpu").split()
        r = subprocess.run([sys.executable, str(REPO / "remote/more_shards.py"), *small, *args], cwd=root, env=env, input="\n".join(keys) + "\n",
                           text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1500)
        print(r.stdout)
        self.assertEqual(r.returncode, code)
        for key in filter(None, keys):
            self.assertNotIn(key, r.stdout)
        return r.stdout

    def count_matches(self, out, bots):
        """The last summary has every match of these bots, against each other and against the older ones."""
        import clean_shards as C
        from more_shards import MATCHES
        there = {*bots, "today's V4", "no spin on time", "Nexto bot", "Nexto bot trained longest"}
        self.assertEqual(out.split("=== Summary")[-1].count(" (SE "), sum(all(C.plain(b) in there for b in pair) for pair in MATCHES))

    def test_whole_job(self):
        import more_shards
        from bc_loader import load_action_table
        from pick_plays import Value

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "RocketPreTrain"
            make_pc(root)
            data, away = root / "RocketPreTrain/data", Path(tmp) / "b2"
            for i in (1, 2, 3):
                write_shard(Path(tmp) / "away", make_late(drive(i)), i)
            for ours, theirs in (("states", "v2-15hz"), ("labels", "v2-15hz-idm-v2")):
                shutil.move(Path(tmp) / "away/gc" / ours, away / theirs / "gc")
            (Path(tmp) / "sdk/b2sdk").mkdir(parents=True)
            (Path(tmp) / "sdk/b2sdk/v2.py").write_text(B2SDK)
            damaged = away / "v2-15hz/gc/shard_00003.zst"
            damaged.write_bytes(damaged.read_bytes()[:-99])

            self.assertIn("needs the finished job 007", self.run_job(root, "--shards", "3", code=1))
            full, picked = finish_first_job(data)
            shutil.copyfile(root / "checkpoints/nexto_exact/epoch_001.pt", root / "checkpoints/nexto_exact/epoch_002.pt")
            before = hashes(root)
            self.assertIn("hardly show any full tanks", self.run_job(root, "--shards", "3", "--plans", ".9", code=1))
            self.assertEqual(hashes(root), before)

            with ProcessPoolExecutor(2, multiprocessing.get_context("spawn")) as pool:
                more_shards.keep_plays(pool, Value.load(), data, full, 0, Path(tmp) / "kept", 1, "cpu")
            self.check_plays(Path(tmp) / "kept", full, picked)

            # Without keys: five bots on the ten shards.
            out = self.run_job(root, "--shards", "3", keys=("wrong id", "wrong key") * 3)
            self.assertEqual(out.count("did not accept the keys (ValueError)"), 3)
            for text in ("No new shards", "0 new shards are too few", "main.Model is +0.00 goals per game ahead", "no bot is taught by it"):
                self.assertIn(text, out)
            trained = "Training: (.*?), ([0-9,]+) rows, ([0-9]) passes"
            names = [name for name, _, _ in re.findall(trained, out)]
            steps = "both plans in two steps"
            self.assertEqual(names, ["both plans", "no plan", "both plans all plays", steps + " first step", steps, "both plans usual network"])
            for text in (f"both plans all plays, {full.rows:,} rows, 2 passes", f"{steps} first step, {full.rows:,} rows, 2 passes"):
                self.assertIn("Training: " + text, out)
            self.assertLess(int(re.search(f"Training: {steps}, ([0-9,]+) rows, 1 passes", out)[1].replace(",", "")), full.rows / 3)
            self.count_matches(out, names)
            after = hashes(root)
            self.assertEqual({k: after[k] for k in before}, before)
            added = after.keys() - before.keys()
            self.assertEqual({p.parts[3] for p in added if "processed" in p.parts}, {"every-play-v2-lead1"})
            self.assertEqual(sorted(p.name for p in added if "processed" not in p.parts),
                             [f"checkpoint_v4_{name}_1-lead1-mean_{passes}.pt" for name, passes in (
                                 ("both-plans-all-plays", 1), ("both-plans-all-plays", 2), ("both-plans-in-two-steps-first-step", 1),
                                 ("both-plans-in-two-steps-first-step", 2), ("both-plans-in-two-steps", 1), ("both-plans-usual-network", 1),
                                 ("both-plans", 1), ("no-plan", 1))] + ["more_shards-lead1.json"])

            # Nexto's own play comes with other numbers for the same moves.
            x, table = collect_nexto(root / "data", full)
            nexto = more_shards.nexto_play(Path(tmp) / "nexto", root / "data")
            z, labels = rows_of(nexto)
            actions = np.concatenate([np.load(p) for p in [*sorted((root / "data/nexto_exact_v3").glob("train/*/actions.npy")), root / "data/nexto_exact_more/train/part_0000/actions.npy"]])
            self.assertTrue(np.array_equal(z, np.concatenate([x] * 3)))
            self.assertTrue(np.array_equal(load_action_table()[labels["topk_ids"][:, 0]], table[actions]))
            before = hashes(root)

            # There is no fifth shard, the fourth one is damaged, and the first pair of keys is wrong.
            out = self.run_job(root, "--shards", "5", "--delete-repaired-rows", "--both", "--kind", steps, keys=("wrong id", "wrong key", *KEYS))
            for text in ("Backblaze has 3 labelled shards", "Of the 4 wanted ones 3 are there", "enough for", "Shards [3] failed",
                         "Going on without shards [3]", "2/3 new shards"):
                self.assertIn(text, out)
            new = [name for name, _, _ in re.findall(trained, out)]
            self.assertEqual(new, ["Nexto bot light", *(steps + size + step for size in (
                " more games", " usual network", " usual network more games", " more games wide") for step in (" first step", ""))])
            self.count_matches(out, [*names[:5], *new])
            after = hashes(root)
            self.assertFalse(list((data / "processed").glob("cleaned-*")))
            before = {k: v for k, v in before.items() if k.name != "more_shards-lead1.json" and not any(part.startswith("cleaned-") for part in k.parts)}
            self.assertEqual({k: after[k] for k in before}, before)  # nothing else that was there has changed
            added = after.keys() - before.keys()
            self.assertEqual({p.parts[3] for p in added if "processed" in p.parts}, {"every-play-v2-lead1"})
            self.assertFalse([p for p in added if "gc" in p.parts and "processed" not in p.parts])  # the downloads are gone
            # Running it again reuses the finished work, without asking for keys.
            again = self.run_job(root, "--shards", "3", "--both", "--kind", steps, keys=())
            self.assertNotIn("Paste", again)
            self.assertNotIn("Training: ", again)
            self.assertEqual(hashes(root), after)


if __name__ == "__main__":
    unittest.main()
