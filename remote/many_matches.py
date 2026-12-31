"""Many 1v1 matches at once, for PPO and for quick scores: 100,000 rows a second and more on a few processor cores.

nexto_bc.Match drives one match through RLGym. This drives hundreds of arenas of the same RocketSim package, which moves them on all
processor cores with one call (Arena.multi_step), and has the same ObservationBuilder work out all their rows together. So there is
nothing to compile, and physics and inputs are those of every scored match: test_many_matches.py holds the two against each other.

    sim = Matches(512, seed, table, longest=450, idle=225)
    rows = sim.observe()                    # [512, 2, 234], blue and orange
    cut, last = sim.step(moves)             # moves [512, 2]: numbers of the table, held for 8 ticks
    sim.reward, sim.done, sim.scorer        # what that decision led to
"""
import random
from operator import attrgetter
from pathlib import Path

import numpy as np

from model.observation import INVERT, Ball, Car, ObservationBuilder

TICKS = 8
FLAGS = attrgetter("wheels_with_contact", "has_double_jumped", "has_flipped", "air_time_since_jump", "is_jumping", "flip_time", "is_demoed", "demo_respawn_timer")
_ready = False


def simulator():
    """The RocketSim package, with the field's walls."""
    global _ready
    import RocketSim
    if not _ready:
        from rlgym.rocket_league import sim
        try:
            RocketSim.init(str(Path(sim.__file__).parent / "collision_meshes"))
        except RuntimeError as error:  # RLGym's engine did it before
            if "already" not in str(error).lower():
                raise
        _ready = True
    return RocketSim


class Matches:
    """n matches, both cars of each. match: they go on after a goal for as long as they are asked to, as in compare_bots.play.
    Without it a new kick-off also comes after `longest` decisions, or `idle` ones without a touch, which doesn't count as an
    end of the play. A goal is worth 1 to one side and -1 to the other.
    lifted: RocketSim's own kick-offs. There the rows of the first decision say that all wheels are in the air and a flip is left, and
    after a goal the cars still move a little from their last moments. Only for tests that began with them. All others start as in every
    scored match, and in all that a bot learns from: new cars that stand on their wheels."""

    def __init__(self, n, seed, table, match=False, longest=0, idle=0, lifted=False):
        S = simulator()
        from rlgym.rocket_league.common_values import BOOST_CONSUMPTION_RATE, GOAL_THRESHOLD, GRAVITY
        self.S, self.n, self.goal, self.rng, self.lifted = S, n, GOAL_THRESHOLD, random.Random(seed), lifted
        self.longest, self.idle = (0, 0) if match else (longest, idle)
        names = "throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake"
        self.moves = [S.CarControls(**{name: bool(v) if i > 4 else float(v) for i, (name, v) in enumerate(zip(names, move))}) for move in table]
        self.arenas, rules = [S.Arena(S.GameMode.SOCCAR) for _ in range(n)], S.MutatorConfig()
        rules.gravity, rules.boost_used_per_second = S.Vec(0, 0, -GRAVITY), BOOST_CONSUMPTION_RATE  # as RLGym's engine sets them, 33.3 instead of 33.33
        for arena in self.arenas:
            arena.set_mutator_config(rules)
        self.cars = [None] * (2 * n)
        self.pads = [arena.get_boost_pads() for arena in self.arenas]
        self.builder = ObservationBuilder()
        xy = np.array([pad.get_pos().as_tuple()[:2] for pad in self.pads[0]], np.float32)
        far = np.linalg.norm(self.builder.pad_xy[:, None] - xy[None], axis=-1)
        self.order = far.argmin(1)
        if len(np.unique(self.order)) != 34 or far.min(1).max() > 2.01:
            raise RuntimeError("The simulator's boost pads aren't those of the rows")
        self.age, self.since, self.hit = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
        self.wait, self.there = np.zeros((n, 34), np.float32), np.ones((n, 34), bool)  # seconds until a pad is back, in the simulator's order
        self.reward, self.done, self.scorer = np.zeros((n, 2), np.float32), np.zeros(n, np.uint8), np.full(n, -1, np.int8)
        self.touched = np.zeros((n, 2), bool)
        self.car, self.flags, self.ball = np.zeros((n, 2, 36), np.float32), np.zeros((n, 2, 6), np.float32), np.zeros((n, 25), np.float32)
        self.kick_off(range(n))

    def kick_off(self, some):
        S = self.S
        for i in some:
            arena, both = self.arenas[i], slice(2 * i, 2 * i + 2)
            if not (self.lifted and arena.get_cars()):
                for car in arena.get_cars():
                    arena.remove_car(car)
                self.cars[both] = [arena.add_car(team, S.CarConfig(S.CarConfig.OCTANE)) for team in (S.Team.BLUE, S.Team.ORANGE)]
            arena.reset_kickoff(self.rng.getrandbits(30))
            for car in self.cars[both]:
                if not self.lifted:  # as RLGym's KickoffMutator has them
                    state = car.get_state()
                    state.wheels_with_contact, state.boost = (True,) * 4, 33.3
                    car.set_state(state)
                car.set_controls(self.moves[0])
        some = list(some)
        self.age[some] = self.since[some] = 0
        self.hit[some] = False
        self.wait[some], self.there[some] = 0, True
        self.read(some)

    def read(self, some=None):
        """Everything that a row needs, from the simulator."""
        rows = range(self.n) if some is None else some
        states = [self.arenas[i].get_gym_state() for i in rows]
        at = slice(None) if some is None else some
        cars = np.stack([car for state in states for car in state[3:]])[:, 0].reshape(-1, 2, 36)
        self.car[at], self.ball[at] = cars, np.stack([state[2] for state in states])[:, 0]
        cars = self.cars if some is None else [car for i in some for car in self.cars[2 * i:2 * i + 2]]
        for k in np.flatnonzero(self.car[at][..., 7]):  # get_gym_state turns a demolished car a little, get_state doesn't
            way = cars[k].get_state().rot_mat
            self.car[k // 2 if some is None else some[k // 2], k % 2, 24:33] = *way.forward.as_tuple(), *way.right.as_tuple(), *way.up.as_tuple()
        flags = np.array([(sum(wheels) >= 3, not (doubled or flipped) and since < 1.25, jumping, flipped and flip_time < .65, gone, back)
                          for wheels, doubled, flipped, since, jumping, flip_time, gone, back in map(FLAGS, [car.get_state() for car in cars])], np.float32)
        self.flags[at] = flags.reshape(-1, 2, 6)
        there = np.stack([state[1] for state in states])[:, 0] > .5
        self.wait[at] = np.maximum(self.wait[at] - TICKS / 120, 0) if some is None else self.wait[at]
        for k, pad in zip(*np.nonzero(~there & (self.there[at] | (self.wait[at] <= 0)))):  # taken just now, or again as soon as it was back
            i = k if some is None else some[k]
            self.wait[i, pad] = self.pads[i][pad].get_state().cooldown
        self.wait[at] *= ~there
        self.there[at] = there

    def observe(self, some=None):
        """What both cars see, [n, 2, 234]. Clock and score are 0: no bot of ours sees them."""
        at = slice(None) if some is None else some
        car, flags, ball, side = self.car[at], self.flags[at], self.ball[at], np.stack([np.ones(3, np.float32), INVERT])[None]

        def seen(k):
            """Both cars, own ones first (k = 0) or the others (k = 1), as the team sees them that plays the row."""
            c, f = (car, flags) if k == 0 else (car[:, ::-1], flags[:, ::-1])
            flag = np.stack([f[..., 0], (f[..., 1] > .5) & (f[..., 0] < .5), f[..., 2], f[..., 3]], -1)
            return Car(c[..., 11:14] * side, c[..., 18:21] * side, c[..., 21:24] * side, c[..., 24:27] * side, c[..., 27:30] * side, c[..., 30:33] * side,
                       c[..., 10:11] / 100, flag.astype(np.float32), f[..., 4:5], np.clip(f[..., 5:6] / 3, 0, 1))
        b = ball[:, None]
        env = np.zeros((*car.shape[:2], 7), np.float32)
        env[..., 2] = self.hit[at][:, None]
        env[..., 6] = (~self.hit[at] & (np.linalg.norm(ball[:, :2], axis=1) < 20))[:, None]
        wait = self.wait[at][:, self.order]
        wait = np.stack([wait, wait[:, ::-1]], 1) / self.builder.cooldown
        return np.concatenate(self.builder.build_obs(seen(0), seen(1), Ball(b[..., :3] * side, b[..., 7:10] * side, b[..., 10:13] * side), env, wait), -1)

    def step(self, moves):
        """One decision in every match. Fills reward [n, 2], done [n] (1 goal, 2 cut off) and scorer [n] (0, 1, -1 nobody).
        Returns the numbers of the matches that were cut off, and what their cars saw last."""
        moves = np.asarray(moves).reshape(-1)
        if len(moves) != 2 * self.n or moves.min() < 0 or moves.max() >= len(self.moves):
            raise ValueError("no such moves")
        for car, k in zip(self.cars, moves.tolist()):
            car.set_controls(self.moves[k])
        self.S.Arena.multi_step(self.arenas, TICKS)
        self.read()
        self.touched = self.car[..., 9] > .5
        any_touch = self.touched.any(1)
        self.hit |= any_touch
        self.age += 1
        self.since = np.where(any_touch, 0, self.since + 1)
        y = self.ball[:, 1]
        goal = np.abs(y) > self.goal
        self.scorer = np.where(goal, y < 0, -1).astype(np.int8)
        self.reward[:, 0] = np.where(goal, np.sign(y), 0)
        self.reward[:, 1] = -self.reward[:, 0]
        cut = ~goal & ((self.longest > 0) & (self.age >= self.longest) | (self.idle > 0) & (self.since >= self.idle))
        self.done = (goal + 2 * cut).astype(np.uint8)
        found = np.flatnonzero(cut)
        last = self.observe(found) if len(found) else np.zeros((0, 2, 234), np.float32)
        if len(over := np.flatnonzero(goal | cut)):
            self.kick_off(over.tolist())
        return found, last

    def close(self):
        self.arenas, self.cars, self.pads = [], [], []
