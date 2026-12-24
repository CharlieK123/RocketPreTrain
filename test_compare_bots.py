"""Scoring checks with scripted bots in the real simulator. No checkpoints needed."""
import unittest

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
    def test_credit_follows_the_bot_not_the_side(self):
        for order in (0, 1):
            bots = [Chaser(), Idle()][::1 if order == 0 else -1]
            goals, stats = cb.play(*bots, games=4, steps=600)
            chaser, idle = goals[:, order], goals[:, 1 - order]
            # Holds on both sides, since sides alternate between games.
            self.assertTrue((chaser >= idle).all(), goals)
            self.assertGreater(chaser.sum(), idle.sum() + 3)
            for game in stats:
                self.assertGreater(game[order].t["touches"], 3)
                # The idle car still gets pushed around.
                self.assertGreater(game[order].t["speed"], 2 * game[1 - order].t["speed"])

    def test_landings_and_stuck_time(self):
        from types import SimpleNamespace as N

        def car(ground, z, up):
            return N(is_demoed=False, on_ground=ground, ball_touches=0, boost_amount=0, is_flipping=False,
                     physics=N(position=np.array([0, 0, z]), up=np.array([0, 0, up]), linear_velocity=np.zeros(3)))
        s = cb.Stats()
        frames = ([car(True, 17, 1)] + [car(False, 300, 1)] * 10 + [car(True, 17, 1)]  # clean
                  + [car(False, 300, -1)] * 10 + [car(False, 40, -1)] * 5 + [car(True, 17, 1)]  # on its roof
                  + [car(False, 30, 1)] * 2 + [car(True, 17, 1)])  # a small hop is not a landing
        for f in frames:
            s.update(f, np.zeros(3))
        self.assertEqual((s.t["landings"], s.t["clean"], s.t["stuck"]), (2, 1, 5))


if __name__ == "__main__":
    unittest.main()
