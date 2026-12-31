"""Replay and live observations must agree on the same RocketSim states.

Writes simulator states as a v2-15hz shard, including the exporter's pitch/roll
flip confirmed on real shards, then compares the real loader against from_sim.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import zstandard as zstd

import bc_loader as L
from model.observation import MatchContext, ObservationBuilder

AGENTS = ("blue-0", "orange-0")
FLIP = np.diag([1.0, 1.0, -1.0])


def car_columns(car):
    p = car.physics
    basis = np.stack((p.forward, p.right, p.up), axis=1)
    out = np.zeros(26)
    out[:9] = np.r_[p.position, p.linear_velocity * 10, p.angular_velocity * 1000]
    out[9:18] = (FLIP @ basis @ FLIP).T.ravel()
    out[18] = round(car.boost_amount * 2.55)
    return out


def raw_row(state):
    b = state.ball
    row = np.zeros(70)
    row[:9] = np.r_[b.position, b.linear_velocity * 10, b.angular_velocity * 1000]
    row[10:36] = car_columns(state.cars[AGENTS[0]])
    row[36:62] = car_columns(state.cars[AGENTS[1]])
    row[62:70] = 200, 0, 1, 2, 1, 1, 0, 1 / 15
    return row


class TestReplayMatchesLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rlgym.rocket_league.sim import RocketSimEngine
        from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator

        L.init_sim()
        engine = RocketSimEngine(rlbot_delay=False)
        rng = np.random.default_rng(0)
        cls.states, cls.kinds = [], []
        for i in range(400):
            state = engine.create_base_state()
            FixedTeamSizeMutator(1, 1).apply(state, {})
            KickoffMutator().apply(state, {})
            state.ball.position = rng.uniform([-3000, -4000, 200], [3000, 4000, 1500])
            state.ball.linear_velocity = rng.uniform(-1500, 1500, 3)
            state.ball.angular_velocity = rng.uniform(-3, 3, 3)
            kind = ("air", "wall", "floor")[i % 3]
            for k, a in enumerate(AGENTS):
                p = state.cars[a].physics
                y = (rng.uniform(500, 2300)) * (1 if k else -1)
                heading = rng.uniform(-np.pi, np.pi)
                if kind == "air":
                    p.position = np.array([rng.uniform(-3000, 3000), y, rng.uniform(500, 1500)])
                    p.euler_angles = rng.uniform([-1.5, -3.1, -3.1], [1.5, 3.1, 3.1])
                    p.angular_velocity = rng.uniform(-3, 3, 3)
                elif kind == "floor":
                    p.position = np.array([rng.uniform(-3000, 3000), y, 17.0])
                    p.euler_angles = np.array([0, heading, 0])
                else:
                    side = rng.choice([-1, 1])
                    up = np.array([-side, 0.0, 0.0])
                    fwd = np.array([0, np.cos(heading), np.sin(heading)])
                    p.position = np.array([side * 4079.0, y, rng.uniform(600, 1200)])
                    p.rotation_mtx = np.stack((fwd, np.cross(up, fwd), up), axis=1)
                p.linear_velocity = p.forward * 900
                state.cars[a].boost_amount = float(rng.integers(0, 101))
            cls.states.append(engine.set_state(state, {}))
            cls.kinds.append(kind)
        engine.close()
        cls.raw = np.array([raw_row(s) for s in cls.states]).astype("<f2")

    def write_shard(self, root):
        n = len(self.raw)
        path = root / "shard_00000.zst"
        path.write_bytes(zstd.compress(self.raw.tobytes()))
        path.with_suffix(".json").write_text(json.dumps({
            "feature_names": L.FEATURE_NAMES, "shape": [n, 70], "dtype": "float16",
            "replays": [{"start": 0, "length": n, "self_team": "blue", "car_bodies": [23, 23]}]}))
        return path

    def test_observations_match(self):
        builder = ObservationBuilder()
        # Live pad order as nexto_bc.Match sets it; every pad here is ready.
        builder._sim_pad_order = np.arange(34)
        context = MatchContext(200, False, True, 2, 1, False)
        checked = {}
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_shard(Path(tmp))
            shard = L.Shard.local(path, Path(tmp) / "cache")
            L.prepare(path, shard.cache)
            for batch in L.build_bc_loader([shard], 128, shuffle=False, device=None, require_labels=False):
                replay = np.concatenate(builder.from_bc(batch), -1)
                for obs, row, view in zip(replay, batch.row, batch.perspective):
                    state = self.states[row]
                    live = builder.flatten(builder.from_sim(AGENTS[view], state, context))
                    # Air/flip state is inferred from history, and these poses have none.
                    keep = np.ones(234, bool)
                    keep[[17, 18, 19, 43, 44, 45]] = False
                    # Contact on independent poses follows the previous row's history too.
                    keep[[16, 42]] = False
                    np.testing.assert_allclose(obs[keep], live[keep], atol=0.012,
                                               err_msg=f"{self.kinds[row]} row {row} view {view}")
                    checked[self.kinds[row], int(view)] = checked.get((self.kinds[row], int(view)), 0) + 1
        self.assertEqual(len(checked), 6)
        self.assertGreater(min(checked.values()), 100)

    def test_iter_batches_is_corrected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_shard(Path(tmp))
            for i, batch in enumerate(L.iter_batches(path, 1)):
                p = self.states[i].cars[AGENTS[0]].physics
                for ours, live in ((batch.player.forward, p.forward), (batch.player.right, p.right),
                                   (batch.player.up, p.up)):
                    np.testing.assert_allclose(ours[0], live, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
