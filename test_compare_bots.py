"""Scoring checks with scripted bots in the real simulator. No checkpoints needed."""
import unittest
from unittest.mock import patch

import numpy as np

import compare_bots as cb


class Chaser:
    """Drives at the ball using only the observation, so it works for either team."""
    def act(self, obs):
        ball = obs[:, 48:51]  # car-local forward, right, up
        out = np.zeros((len(obs), 8), np.float32)
        out[:, 0] = out[:, 6] = 1
        out[:, 1] = np.clip(4 * np.arctan2(ball[:, 1], ball[:, 0]), -1, 1)
        return out


class Idle:
    def act(self, obs):
        return np.zeros((len(obs), 8), np.float32)


class TestScoring(unittest.TestCase):
    def test_driving_stats_follow_the_bot_not_the_side(self):
        for order in (0, 1):
            bots = [Chaser(), Idle()][::1 if order == 0 else -1]
            _, stats = cb.play(*bots, games=4, steps=600)
            for game in stats:
                self.assertGreater(game[order].t["touches"], 3)
                # The idle car still gets pushed around.
                self.assertGreater(game[order].t["speed"], 2 * game[1 - order].t["speed"])

    def test_goals_follow_the_bot_not_the_side(self):
        class ShotOnOrange(cb.Match):
            """The first ball of each game flies into the orange goal, so blue scores once."""
            def new_game(self):
                super().new_game()
                self.state.ball.position = np.array([0, 4500, 300], np.float32)
                self.state.ball.linear_velocity = np.array([0, 2500, 0], np.float32)
                self.state = self.engine.set_state(self.state, {})

        with patch.object(cb, "Match", ShotOnOrange):
            goals, stats = cb.play(Idle(), Idle(), games=2, steps=30)
            with patch.object(cb, "KICKOFF", 2):  # the ball needs longer than two steps
                _, late = cb.play(Idle(), Idle(), games=2, steps=30)
        # The first bot is blue in game 0 and orange in game 1.
        np.testing.assert_array_equal(goals, [[1, 0], [0, 1]])
        np.testing.assert_array_equal([[bot.t["kickoff_goals"] for bot in game] for game in stats], goals)
        self.assertEqual(sum(bot.t["kickoff_goals"] for game in late for bot in game), 0)

    def test_landings_and_stuck_time(self):
        from types import SimpleNamespace as N

        def car(ground, z, up, boost=0):
            return N(is_demoed=False, on_ground=ground, ball_touches=0, boost_amount=boost, is_flipping=False,
                     physics=N(position=np.array([0, 0, z]), up=np.array([0, 0, up]), linear_velocity=np.zeros(3)))
        s = cb.Stats()
        frames = ([car(True, 17, 1)] + [car(False, 300, 1)] * 10 + [car(True, 17, 1)]  # clean
                  + [car(False, 300, -1)] * 10 + [car(False, 40, -1)] * 5 + [car(True, 17, 1)]  # on its roof
                  + [car(False, 30, 1)] * 2 + [car(True, 17, 1)])  # a small hop is not a landing
        for f in frames:
            s.update(f, np.zeros(3))
        self.assertEqual((s.t["landings"], s.t["clean"], s.t["stuck"]), (2, 1, 5))
        for boost in (33, 45, 100, 100, 90, 100, 50, 33, 100):  # a small pad, full, too full to tell, full after a kick-off
            s.update(car(True, 17, 1, boost), np.zeros(3))
        self.assertEqual(s.t["tanks"], 2)


if __name__ == "__main__":
    unittest.main()
