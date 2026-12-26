"""The RLGym environment gives the rows and plays the moves of nexto_bc.Match, to the last bit, in the real simulator."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent / "remote"))
from bc_loader import PAD_XY, load_action_table
from model.observation import ObservationBuilder
import rlgym_env
from rlgym_check import same, side_by_side, whole_bot
from rlgym_env import make_env, pad_order

TABLE = load_action_table()


def chaser(seed):
    """Drives at the ball, and presses something else now and then. So there are touches, goals and demolitions."""
    rng = np.random.default_rng(seed)

    def act(row):
        if rng.random() < .15:
            return TABLE[rng.integers(len(TABLE))][None]
        steer = np.clip(3 * np.arctan2(row[0, 49], row[0, 48]), -1, 1)
        return TABLE[np.abs(TABLE - np.float32([1, steer, 0, steer, 0, 0, 1, 0])).sum(1).argmin()][None]
    return act


class RLGymEnv(unittest.TestCase):
    def test_same_rows(self):
        c = side_by_side([[chaser(1), chaser(2)] for _ in range(2)], TABLE, 6000, 1)
        print(c)
        self.assertTrue(same(c), c)
        self.assertGreater(c["goals"], 0, c)
        self.assertGreater(c["rows in overtime"], 0, c)

    def test_one_tick_late_is_noticed(self):
        """RLGym's engine holds every move back by a tick unless it is told not to."""
        engine = rlgym_env.RocketSimEngine
        with mock.patch.object(rlgym_env, "RocketSimEngine", lambda rlbot_delay: engine()):
            c = side_by_side([[chaser(1), chaser(2)] for _ in range(2)], TABLE, 200, 1)
        self.assertFalse(same(c), c)

    def test_a_demolished_car(self):
        """Its row, and what the other one sees of it, in the match and in the environment."""
        from nexto_bc import AGENTS, Match
        match, env = Match(), make_env()
        match.new_game()
        env.reset()
        state = match.state
        state.cars[AGENTS[1]].demo_respawn_timer = 1.5
        match.state = match.engine.set_state(state, {})
        rows = env.set_state(state)
        self.assertTrue(match.state.cars[AGENTS[1]].is_demoed)
        rows = np.stack([rows[agent] for agent in AGENTS])
        np.testing.assert_array_equal(match.observation(), rows)
        self.assertEqual(rows[0, 46:48].tolist(), [1, .5])
        self.assertFalse(rows[0, 26:46].any())

    def test_same_bot(self):
        """A whole bot of all_improvements.py: network, boost plan, hidden inputs, and moves drawn from its odds squared."""
        from errand import ErrandNet
        from main import Model
        torch.manual_seed(0)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bot.pt"
            torch.save({"model": Model(sight=True, fine=True).state_dict(), "tanks": ErrandNet().state_dict()}, path)
            players, table = whole_bot(path, 5)
            c = side_by_side(players, table, 300, 5)
        self.assertTrue(same(c), c)

    def test_pads(self):
        """The simulator has four pads in another order than the rows, and RLGym's list one that is 2 units off, which the builder refuses."""
        from rlgym.rocket_league.common_values import BOOST_LOCATIONS
        env = make_env()
        order = pad_order(env.transition_engine, env.obs_builder.builder)
        self.assertEqual(sorted(order), list(range(34)))
        self.assertEqual(np.flatnonzero(order != np.arange(34)).tolist(), [13, 14, 19, 20])
        env.reset()
        for pad in (0, 13, 19, 27):
            state = env.state
            state.boost_pad_timers[:] = 0
            state.boost_pad_timers[order[pad]] = 2
            blue, orange = env.set_state(state).values()
            self.assertEqual(np.flatnonzero(blue[65::5]).tolist(), [pad])
            self.assertEqual(np.flatnonzero(orange[65::5]).tolist(), [33 - pad])
        far = np.linalg.norm(np.float32(BOOST_LOCATIONS)[:, None, :2] - PAD_XY[None], axis=2).min(1)
        self.assertEqual(int((far > 1).sum()), 1)
        with self.assertRaises(ValueError):
            ObservationBuilder()._pad_order()


if __name__ == "__main__":
    unittest.main()
