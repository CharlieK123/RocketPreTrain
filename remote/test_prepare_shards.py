"""Hold prepare_shards.py and fast_rows.py against the way that shards were prepared before, on simulated shards.

The simulated driving gets what replays have and it doesn't: kick-offs, goals, demolitions, cars that stand still for a
row, other times between rows, two kinds of car, and players whose inputs were recorded before their car moved.
"""
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "remote"), str(REPO)]
import prepare_shards  # noqa: E402
from test_retrain import FRAMES, GAMES, drive, write_shard  # noqa: E402

BODIES = [23, 403], [4284, None], [403, 1]


def hop(seed):
    """Two cars that drive and jump again and again, one of them with its inputs ahead of its body."""
    import RocketSim as rs
    rng, arena, rows = np.random.default_rng(seed), rs.Arena(), []
    cars = [arena.add_car(t, rs.CarConfig.OCTANE) for t in (rs.Team.BLUE, rs.Team.ORANGE)]
    for k, car in enumerate(cars):
        s = rs.CarState()
        s.pos, s.vel, s.boost = rs.Vec(1500 - 3000 * k, -3500 + 7000 * k, 17), rs.Vec(0, 600 - 1200 * k, 0), 30
        s.rot_mat = rs.RotMat(0, 1 - 2 * k, 0, 2 * k - 1, 0, 0, 0, 0, 1)
        car.set_state(s)
    count, held = np.zeros((2, 3), int), np.zeros((2, 3), bool)
    for t in range(FRAMES):
        row, b = np.zeros(70), arena.ball.get_state()
        row[:6] = np.r_[b.pos.as_tuple(), np.multiply(b.vel.as_tuple(), 10)]
        for k, (car, o) in enumerate(zip(cars, (10, 36))):
            s, up = car.get_state(), t % 22 in (3 + 5 * k, 4 + 5 * k)
            twice = up or (t % 44 == 6 + 5 * k)
            now = np.array([s.is_jumping, s.is_flipping, s.has_double_jumped])
            count[k] += now != held[k]
            held[k] = now
            m = s.rot_mat
            row[o:o + 9] = np.r_[s.pos.as_tuple(), np.multiply(s.vel.as_tuple(), 10), np.multiply(s.ang_vel.as_tuple(), 1000)]
            row[o + 9:o + 18] = np.r_[np.multiply(m.forward.as_tuple(), [1, 1, -1]), np.multiply(m.right.as_tuple(), [1, 1, -1]),
                                      np.multiply(m.up.as_tuple(), [-1, -1, 1])]
            row[o + 18:o + 23] = s.boost * 2.55, *count[k], t % 9 < 4
            c = rs.CarControls()
            c.throttle, c.steer, c.jump, c.boost, c.pitch = 1, float(rng.uniform(-.2, .2)), twice, t % 9 < 4, -1. if twice and not up else 0.
            car.set_controls(c)
        row[62:70] = 300 - t / 15, 0, 1, 0, 0, 0, 0, 1 / 15
        rows.append(row)
        arena.step(8)
    rows, ahead = np.array(rows), 2 + seed % 2  # a real car shows a jump a row later than the simulated one
    rows[:-ahead, 55:59] = rows[ahead:, 55:59]
    return rows


def lifelike(raw, seed):
    rng, a = np.random.default_rng(seed), raw.astype(np.float64).reshape(GAMES, FRAMES, 70)
    for g, game in enumerate(a):
        if g % 4 == 0:
            game[:] = hop(g // 4)
        else:
            flags = np.cumsum(rng.random((FRAMES, 6)) < .06, axis=0)
            game[:, 29:32], game[:, 55:58] = flags[:, :3], flags[:, 3:]
            game[:, [32, 58]] = rng.random((FRAMES, 2)) < .3
        if g % 4 == 1:  # a kick-off that both wait for, and a goal
            game[:12, 13:19] = game[:12, 39:45] = 0
            game[:20, 64], game[:20, 68] = 0, 1
            game[110:, 65 + g % 2] = 1
            game[110:, 67] = 1 - 2 * (g % 2)
            game[125:140, 64], game[125:140, 68] = 0, 1
            game[125:140, :9] = 0
            game[125:140, 2] = 93
        if g % 4 == 2:  # a demolition
            o = 10 + 26 * (g % 8 == 2)
            game[60:90, o:o + 18], game[60:90, o + 24], game[60:90, o + 25] = 0, 1, np.linspace(3, 0, 30)
        if g % 4:
            game[:, 69] = rng.choice([4, 8, 8, 8, 12], FRAMES) / 120
            game[70, 69] = .3
            for o in (0, 10, 36):  # rows without a new body
                for t in np.flatnonzero(rng.random(FRAMES - 1) < .15) + 1:
                    game[t, o:o + (18 if o else 9)] = game[t - 1, o:o + (18 if o else 9)]
    return a.reshape(-1, 70).astype("<f2")


def dying(pipe, data, name):
    """A process that Windows ends at its second shard."""
    pipe.recv()
    pipe.send(("done", 1, 4, .1))
    pipe.recv()
    os._exit(1)


class TestPrepareShards(unittest.TestCase):
    def run_job(self, root, *args):
        env = {**os.environ, "PYTHONPATH": f"{REPO}{os.pathsep}{REPO / 'remote'}", "PYTHONUTF8": "1"}
        r = subprocess.run([sys.executable, REPO / "remote/prepare_shards.py", "--device", "cpu", *args], cwd=root, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        print(out := r.stdout.decode("utf-8", "replace"))
        return r.returncode, out

    def test_same_as_before(self):
        import bc_loader as L
        import loader
        import more_shards
        from every_play import Plays
        from pick_plays import Value

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            data = root / "RocketPreTrain/data"
            L.init_sim()
            for i in range(3):
                write_shard(data, lifelike(drive(i), i), i)
                about = data / f"gc/states/shard_{i:05d}.json"
                meta = json.loads(about.read_text())
                for g, game in enumerate(meta["replays"]):
                    game["car_bodies"] = BODIES[g % 3]
                about.write_text(json.dumps(meta))
            broken = data / "gc/states/shard_00002.zst"
            whole = broken.read_bytes()
            broken.write_bytes(whole[:len(whole) // 2])
            shutil.copy(broken, data / "gc/states/shard_00003.zst")  # still without its labels
            folder = data / prepare_shards.FOLDER
            (folder / "shard_00001.partial").mkdir(parents=True)  # stopped here the last time
            (folder / "shard_00001.partial/inputs.npy").write_bytes(b"half")

            code, out = self.run_job(root, "--workers", "2")
            self.assertEqual(code, 1)
            self.assertIn("3 shards with labels are here", out)
            self.assertIn("shard   2 FAILED", out)
            self.assertIn("2 shards are ready", out)
            self.assertEqual(sorted(p.name for p in folder.iterdir() if "partial" not in p.name), ["shard_00000", "shard_00001"])
            before = {p: p.stat().st_mtime_ns for p in folder.glob("shard_0000[01]/*")}
            broken.write_bytes(whole)
            code, out = self.run_job(root)
            self.assertEqual(code, 0)
            self.assertIn("1 of them still have to be prepared", out)
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in before})
            self.assertIn("0 of them", self.run_job(root)[1])

            then = data / prepare_shards.BEFORE
            with ProcessPoolExecutor(2, multiprocessing.get_context("spawn")) as pool:
                for i in range(2):
                    shard = loader._prepare_one(data, "gc", i, loader.BLOCK_ROWS)
                    more_shards.keep_plays(pool, Value.load(), data, shard, i, root / "before", 1, "cpu")
                    self.as_before(data, i)
                    self.compare(root / f"before/shard_{i:05d}", then / f"shard_{i:05d}")
                    self.on_time(then / f"shard_{i:05d}", folder / f"shard_{i:05d}")
            mine, theirs = Plays([then / "shard_00000"], best=True, device="cpu"), Plays([root / "before/shard_00000"], best=True, device="cpu")
            self.assertLess(abs(mine.rows - theirs.rows), 20)
            self.assertEqual(sum(len(batch.top1) for batch in mine(0)), mine.rows)

    def as_before(self, data, i):
        """A shard with the labels of jobs 007 to 014, in this process."""
        import fast_rows
        judge, rows = prepare_shards.Judge("cpu"), 2 * GAMES * FRAMES
        room = SharedMemory(create=True, size=2 * rows * (4 + 98 * 2))

        def value_of(rows, count):
            judge(room, rows, count)
            return prepare_shards.view(room, rows)[0][:count].copy()
        try:
            with patch.object(fast_rows, "best_plays", partial(fast_rows.best_plays, as_before=True)), patch.object(prepare_shards, "FOLDER", prepare_shards.BEFORE):
                prepare_shards.prepare(data, i, fast_rows.Tools(), room, value_of)
        finally:
            room.close()
            room.unlink()

    def on_time(self, then, now):
        """The new labels change what they are meant to: the button, the car's own jump and flip, and extra rows of flips."""
        import bc_loader as L
        old, new = ({p.stem: np.load(p) for p in folder.glob("*.npy")} for folder in (then, now))
        self.assertEqual(old.keys(), new.keys())
        self.assertEqual({name: v.dtype for name, v in old.items()}, {name: v.dtype for name, v in new.items()})
        self.assertEqual(1, len({len(v) for v in new.values()}))
        key = [v["row"].astype(np.int64) * 2 + v["perspective"] for v in (old, new)]
        same = np.intersect1d(*key, return_indices=True)
        self.assertGreater(len(same[0]) / len(key[0]), .9)
        a, b = (v[k] for v, k in zip((old["inputs"], new["inputs"]), same[1:]))
        flags = [16, 17, 18, 19, 42, 43, 44, 45]
        others = np.setdiff1d(np.arange(64), flags)
        stored = (a[:, :3] == b[:, :3]).all(1)  # not one of the extra rows, which show another moment
        self.assertGreater(stored.mean(), .95)
        self.assertTrue(np.array_equal(a[np.ix_(stored, others)], b[np.ix_(stored, others)]))
        jumps = L.load_action_table()[:, 5] > .5
        first, second = (jumps[v["moves"][k, 0]][stored] for v, k in zip((old, new), same[1:]))
        self.assertGreater((first != second).mean(), .001)

    def compare(self, old, new):
        from every_play import BEST
        old, new = ({p.stem: np.load(p) for p in folder.glob("*.npy")} for folder in (old, new))
        self.assertEqual(old.keys(), new.keys())
        best = old["how_good"] > BEST
        old = {name: v[best] for name, v in old.items()}
        self.assertGreater(len(np.unique(old["plans"][:, 1])), 5)
        a, b = (v["row"].astype(np.int64) * 2 + v["perspective"] for v in (old, new))
        in_new, in_old = np.isin(a, b), np.isin(b, a)
        print(f"  {len(a):,} plays before, {len(b):,} now, {in_new.mean():.2%} of them the same")
        # A pad's place is worked out again from FP16, so a play at the edge of the best quarter can fall on the other side.
        self.assertGreater(in_new.mean(), .995)
        self.assertGreater(in_old.mean(), .995)
        for name in old.keys() - {"how_good"}:
            self.assertEqual(old[name].dtype, new[name].dtype, name)
            self.assertTrue(np.array_equal(old[name][in_new], new[name][in_old]), name)
        self.assertLess(np.median(np.abs(old["how_good"][in_new] - new["how_good"][in_old])), .002)

    def test_the_simulated_shards_have_it_all(self):
        """Otherwise the comparison says little."""
        import bc_loader as L
        import fast_rows as F
        import more_shards

        L.init_sim()
        raw = lifelike(drive(0), 0)
        a = L.fix_orientation(raw.astype(np.float32))
        games = [a[g:g + FRAMES] for g in range(0, len(a), FRAMES)]
        early = F.early_by(games)
        self.assertEqual({0, 1, 2}, set(early[:, 1]))
        ids = np.random.default_rng(0).integers(0, 279, (len(raw), 2))
        back = more_shards.early_rows((raw, ids, [(FRAMES, None, None)] * GAMES))
        self.assertTrue(np.array_equal(early > 0, back.reshape(GAMES, FRAMES, 2).any(1)))
        valid = np.concatenate([L.valid_rows(g) for g in games])
        self.assertTrue(.5 < valid.mean() < .98)
        self.assertLess(L.countdown_mask(raw).mean(), .99)
        force = L.plan_corrections(raw, [{"start": g, "length": FRAMES} for g in range(0, len(a), FRAMES)], valid)
        self.assertGreater((force >= 0).sum(), 0)

    def test_a_process_is_lost(self):
        """Its shard is left out, and the others go on."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            data = Path(tmp) / "data"
            for i in range(3):
                about = prepare_shards.files_of(data, i)[1]
                about.parent.mkdir(parents=True, exist_ok=True)
                about.write_text(json.dumps({"shape": [100, 70]}))
            with patch.object(prepare_shards, "work", dying):
                self.assertEqual(prepare_shards.run(data, [0, 1, 2], 1, "cpu"), [1, 2])


if __name__ == "__main__":
    unittest.main()
