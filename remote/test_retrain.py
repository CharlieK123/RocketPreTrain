"""Run retrain_v4.py end to end on a small simulated copy of the PC, on the CPU.

Simulated driving is written as flipped v2-15hz shards with made-up labels, and an
"old" cache is prepared without the orientation fix, as the original runs were.
"""
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from loader import _paths  # noqa: E402
GAMES, FRAMES = 60, 200


def unit(v):
    return v / np.linalg.norm(v)


def drive(seed):
    """Two cars started on the floor, walls or in the air, then driven at random."""
    import RocketSim as rs
    import bc_loader as L

    rng, table, arena, rows = np.random.default_rng(seed), L.load_action_table(), rs.Arena(), []
    cars = [arena.add_car(t, rs.CarConfig.OCTANE) for t in (rs.Team.BLUE, rs.Team.ORANGE)]

    def vec(v):
        return np.array(v.as_tuple())

    for game in range(GAMES):
        for k, car in enumerate(cars):
            y, heading = rng.uniform(600, 2200) * (1 if k else -1), rng.uniform(0, 2 * np.pi)
            kind = (game + k) % 3
            if kind == 0:
                up, fwd = np.array([0, 0, 1.0]), np.array([np.cos(heading), np.sin(heading), 0])
                pos = rng.uniform(-2500, 2500), y, 17
            elif kind == 1:
                side = rng.choice([-1, 1])
                up, fwd = np.array([-side, 0, 0.0]), np.array([0, np.cos(heading), np.sin(heading)])
                pos = side * 4079, y, rng.uniform(700, 1300)
            else:
                up = unit(rng.normal(size=3))
                fwd = unit(np.cross(up, rng.normal(size=3)))
                pos = rng.uniform(-2500, 2500), y, rng.uniform(600, 1500)
            s = rs.CarState()
            s.pos, s.vel, s.boost = rs.Vec(*pos), rs.Vec(*(fwd * 1000)), 100
            s.rot_mat = rs.RotMat(*fwd, *np.cross(up, fwd), *up)
            car.set_state(s)
        b = rs.BallState()
        b.pos = rs.Vec(*rng.uniform([-3000, -3500, 200], [3000, 3500, 1500]))
        b.vel = rs.Vec(*rng.uniform(-1200, 1200, 3))
        arena.ball.set_state(b)
        for t in range(FRAMES):
            row, b = np.zeros(70), arena.ball.get_state()
            row[:9] = np.r_[vec(b.pos), vec(b.vel) * 10, vec(b.ang_vel) * 1000]
            for car, o in zip(cars, (10, 36)):
                s = car.get_state()
                m = s.rot_mat
                row[o:o + 9] = np.r_[vec(s.pos), vec(s.vel) * 10, vec(s.ang_vel) * 1000]
                # The exporter's pitch/roll flip.
                row[o + 9:o + 18] = np.r_[vec(m.forward) * [1, 1, -1], vec(m.right) * [1, 1, -1],
                                          vec(m.up) * [-1, -1, 1]]
                row[o + 18] = s.boost * 2.55
            row[62:70] = 300 - t / 15, 0, 1, 0, 0, 0, 0, 1 / 15
            rows.append(row)
            if t % 4 == 0:
                for car in cars:
                    a, c = table[rng.integers(279)], rs.CarControls()
                    c.throttle, c.steer = 1, float(a[1]) * .3
                    c.pitch, c.yaw, c.roll = map(float, a[2:5])
                    c.boost, c.jump = bool(rng.random() < .6), bool(rng.random() < .05)
                    car.set_controls(c)
            arena.step(8)
    return np.array(rows).astype("<f2")


def write_shard(data, raw, index=0):
    import zstandard as zstd
    import bc_loader as L

    n, rng, stem = len(raw), np.random.default_rng(1 + index), f"shard_{index:05d}"
    states, v2, v4 = (data / "gc" / d for d in ("states", "labels", "labels_v4"))
    for d in (states, v2, v4):
        d.mkdir(parents=True, exist_ok=True)

    def save(path, content):
        path.write_bytes(content)
        return hashlib.sha256(content).hexdigest()

    types = dict(zip("789", ("handbrake_on", "handbrake_off", "boost_on")), **{"10": "boost_off"})
    state_sha = save(states / f"{stem}.zst", zstd.compress(raw.tobytes()))
    save(states / f"{stem}.events.bin", zstd.compress(b""))
    meta_sha = save(states / f"{stem}.json", json.dumps({
        "feature_names": L.FEATURE_NAMES, "shape": [n, 70], "dtype": "float16",
        "events": {"columns": ["time", "type", "arg"], "dtype": "float32", "shape": [0, 3], "types": types},
        "replays": [{"start": g * FRAMES, "length": FRAMES, "self_team": "blue", "car_bodies": [23, 23],
                     "ev_start": 0, "ev_length": 0} for g in range(GAMES)]}).encode())
    valid = np.ones(n, bool)
    valid[FRAMES - 1::FRAMES] = False
    shas = {}
    for folder in (v2, v4):
        ids = rng.random((n, 2, 279)).argsort(-1)[..., :16].astype("u2")
        probs = np.maximum(-np.sort(-rng.dirichlet(np.ones(17), (n, 2))[..., :16], -1), 1e-4).astype("f2")
        buffer = io.BytesIO()
        np.savez(buffer, top1=ids[..., 0], conf=probs[..., 0], valid=valid, topk_ids=ids, topk_probs=probs)
        payload = zstd.compress(buffer.getvalue())
        shas[folder] = save(folder / f"{stem}.idm.npz.zst", payload)
        side = {"rows": n, "top_k": 16, "invalid_action_sentinel": 65535, "perspectives": ["player", "opponent"],
                "checkpoint": {"table_sha256": L.TABLE_HASH, "checkpoint_sha256": "c" * 64}, "replays": GAMES,
                "source_shard": f"{stem}.zst", "valid_rows": int(valid.sum()),
                "valid_policy": "exact_v2_valid_mask", "source_state_sha256": state_sha,
                "source_meta_sha256": meta_sha, "v2_labels_sha256": shas[v2],
                "payload_digest": {"size": len(payload), "sha256": shas[folder]}}
        (folder / f"{stem}.idm.json").write_text(json.dumps(side))
    return v4 / f"{stem}.idm.npz.zst", v4 / f"{stem}.idm.json", side


def make_pc(root):
    """RocketPreTrain/ with the replay data nested one level down, as on the real PC."""
    import torch
    import bc_loader as L
    import loader
    from main import Model
    from v4_targets import build_overlay

    data = root / "RocketPreTrain/data"
    L.init_sim()
    label, meta, side = write_shard(data, drive(0))
    row = {"name": side["source_shard"], **{k: side[k] for k in ("rows", "valid_rows", "payload_digest")}}
    with (patch.object(loader, "_signature", lambda: "old"), patch.object(L, "fix_orientation", lambda a: a),
          patch.object(L, "VERSION", 1)):
        base = loader._prepare_one(data, "gc", 0, loader.BLOCK_ROWS)
        build_overlay(base, label, meta, row, "c" * 64, [])
    torch.manual_seed(1)
    torch.save({"epoch": 1, "model": Model().state_dict(), "idm_version": "v4"},
               data.parent / "checkpoint_v4_1.pt")


def hashes(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


class TestRetrain(unittest.TestCase):
    def run_job(self, root, script="retrain_v4.py", args=("--device", "cpu", "--shards", "1", "--games", "2",
                                                          "--steps", "60")):
        env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1"}
        r = subprocess.run([sys.executable, str(REPO / "remote" / script), *args], cwd=root, env=env, text=True,
                           encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1500)
        print(r.stdout)
        self.assertEqual(r.returncode, 0)
        return r.stdout

    def test_whole_job(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "RocketPreTrain"
            make_pc(root)
            before = hashes(root)
            leftover = _paths(root / "RocketPreTrain/data", "gc", 0)[3].with_name("shard_00000.partial-1")
            leftover.mkdir(parents=True)
            (leftover / "00000.obs.npy").write_bytes(b"unfinished")
            out = self.run_job(root)
            self.assertFalse(leftover.exists())
            for text in ("V4 labels found locally", "Rows, order and labels are identical", ": NOT FLIPPED",
                         "Training, saving and reloading all work", "new V4 vs old V4"):
                self.assertIn(text, out)
            after = hashes(root)
            self.assertEqual({k: after[k] for k in before}, before)  # nothing old was touched
            self.assertTrue((root / "RocketPreTrain/checkpoint_v4_orientfix_1.pt").is_file())
            # Running it again reuses the finished work.
            again = self.run_job(root)
            self.assertIn("1 already ready", again)
            self.assertIn("already exists, skipping training", again)
            audit = self.run_job(root, "audit_shards.py", ["--games", "20", "--no-matches"])
            for text in ("Frozen car physics", "V2 labels", "V4 labels"):
                self.assertIn(text, audit)
            self.assertEqual(hashes(root), after)


if __name__ == "__main__":
    unittest.main()
