"""Shared 1v1 observation builder. Put beside consolidated bc_loader.py.

BC: builder.from_bc(batch) (use loader device=None).
PPO: builder.from_sim(agent, state, match_context).
Both return five float32 arrays in order: self, opponent, ball, env, boost.
The RLGym wrapper flattens these for a conventional PPO interface.
"""
from dataclasses import dataclass
import numpy as np

POS_DIV = np.array([4096, 6000, 2044], dtype=np.float32)
POS_SCALE = 5120.0
VEL_SCALE = 2300.0
ANG_SCALE = 5.5
GOALS = np.array([[0, -5120, 321.3875], [0, 5120, 321.3875]], dtype=np.float32)
# Team canonicalization = 180-degree rotation about world z, not reflection.
INVERT = np.array([-1, -1, 1], dtype=np.float32)


def f32(x):
    return np.asarray(x, dtype=np.float32)


def col(x):
    return f32(x)[..., None]


def cat(*xs):
    return np.concatenate(xs, axis=-1).astype(np.float32, copy=False)


@dataclass
class Car:
    pos: np.ndarray
    vel: np.ndarray
    ang: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    boost: np.ndarray
    mechanics: np.ndarray
    demo: np.ndarray
    respawn: np.ndarray


@dataclass
class Ball:
    pos: np.ndarray
    vel: np.ndarray
    ang: np.ndarray


@dataclass
class MatchContext:
    """Supply current scoreboard values, not episode length.
    ball_has_been_hit resets at kickoff; kickoff must match the replay definition.
    """
    seconds_remaining: float
    is_overtime: bool
    ball_has_been_hit: bool
    blue_score: int
    orange_score: int
    kickoff: bool


class ObservationBuilder:
    def __init__(self, pad_xy=None, is_big=None, *, include_mechanics=True,
                 include_flip_window=False):
        # Explicit opt-in for unvalidated continuous mechanic estimates.
        if include_flip_window and not include_mechanics:
            raise ValueError("flip window requires mechanics")
        if pad_xy is None and is_big is None:
            from bc_loader import PAD_XY, IS_BIG
            pad_xy, is_big = PAD_XY, IS_BIG
        self.pad_xy = f32(pad_xy)
        self.is_big = f32(is_big)
        if self.pad_xy.shape != (34, 2) or self.is_big.shape != (34,):
            raise ValueError("Expected 34 pads in bc_loader order")
        if not np.allclose(self.pad_xy[::-1], -self.pad_xy):
            raise ValueError("pad order must be symmetric under team inversion")
        self.pad_pos = np.column_stack((self.pad_xy, np.zeros(34, np.float32)))
        self.cooldown = np.where(self.is_big > 0.5, 10.0, 4.0).astype(np.float32)
        self.include_mechanics = include_mechanics
        self.include_flip_window = include_flip_window
        self._sim_pad_order = None
        # 4 base mechanical flags; optional 2 additional flip-window fields.
        m = (4 + 2 * include_flip_window) if include_mechanics else 0
        self.obj_lengths = (22 + m, 18 + m, 9, 7, 170)
        self.obs_dim = sum(self.obj_lengths)

    def build_obs(self, me, opp, ball, env, pad_recharge):
        """Canonical physical units. Supports leading batch/time dimensions."""
        rot = np.stack((me.forward, me.right, me.up), axis=-2)

        def local(v):
            return np.einsum("...ij,...j->...i", rot, v)

        def rel_points(points):
            return np.einsum("...ij,...pj->...pi", rot,
                             points - me.pos[..., None, :]) / POS_SCALE

        # Self: retain world position/orientation, local velocities + goals.
        goals = rel_points(GOALS).reshape(me.pos.shape[:-1] + (6,))
        self_vec = cat(me.pos / POS_DIV, local(me.vel) / VEL_SCALE,
                       local(me.ang) / ANG_SCALE, me.forward, me.up,
                       me.boost, me.mechanics, goals)

        # Opponent: mask all physical/mechanic features during demolition.
        live = (opp.demo < 0.5).astype(np.float32)
        opp_vec = cat(
            cat(local(opp.pos - me.pos) / POS_SCALE,
                local(opp.vel - me.vel) / VEL_SCALE,
                local(opp.ang) / ANG_SCALE, local(opp.forward), local(opp.up),
                opp.boost, opp.mechanics) * live,
            opp.demo, opp.respawn,
        )

        ball_vec = cat(local(ball.pos - me.pos) / POS_SCALE,
                       local(ball.vel - me.vel) / VEL_SCALE,
                       local(ball.ang) / ANG_SCALE)

        # No score clipping, no hidden future information.
        env_vec = f32(env) / f32([300, 1, 1, 10, 10, 10, 1])
        recharge = np.clip(f32(pad_recharge), 0, 1)
        big = np.broadcast_to(self.is_big, recharge.shape)
        boost_vec = cat(big[..., None], recharge[..., None],
                        rel_points(self.pad_pos))
        boost_vec = boost_vec.reshape(recharge.shape[:-1] + (170,))
        result = (self_vec, opp_vec, ball_vec, env_vec, boost_vec)
        if tuple(x.shape[-1] for x in result) != self.obj_lengths:
            raise ValueError("Unexpected observation dimensions")
        return result

    def _replay_mechanics(self, m):
        if not self.include_mechanics:
            return f32(m.raw)[..., :0]
        values = [m.wheel_contact, m.has_flip, m.jump_active, m.dodge_active]
        if self.include_flip_window:
            values += [m.flip_window_remaining, m.untimed_flip]
        return cat(*values)

    def from_bc(self, batch):
        """Batch from consolidated bc_loader, already team-canonicalized."""
        states, me, opp, pads = batch.inputs()

        def car(c, m):
            return Car(f32(c.position), f32(c.velocity) / 10,
                       f32(c.angular_velocity) / 1000,
                       f32(c.forward), f32(c.right), f32(c.up),
                       f32(c.boost) / 255, self._replay_mechanics(m),
                       f32(c.demolished),
                       np.clip(f32(c.respawn_timer) / 3, 0, 1))

        b = states.ball
        ball = Ball(f32(b.position), f32(b.velocity) / 10,
                    f32(b.angular_velocity) / 1000)
        e = states.env
        env = cat(e.seconds_remaining, e.is_overtime, e.ball_has_been_hit,
                  e.blue_score, e.orange_score, e.score_diff, e.kickoff)
        return self.build_obs(car(states.player, me), car(states.opponent, opp),
                              ball, env, pads)

    def _pad_order(self):
        if self._sim_pad_order is None:
            from rlgym.rocket_league.common_values import BOOST_LOCATIONS
            xy = f32(BOOST_LOCATIONS)[:, :2]
            dist = np.linalg.norm(self.pad_xy[:, None, :] - xy[None, :, :], axis=-1)
            order = dist.argmin(axis=1)
            if len(np.unique(order)) != 34 or np.max(dist[np.arange(34), order]) > 1:
                raise ValueError("RLGym and replay pad coordinates do not match")
            self._sim_pad_order = order
        return self._sim_pad_order

    def _sim_mechanics(self, c):
        if not self.include_mechanics:
            return np.empty(0, np.float32)
        ground = bool(c.on_ground)
        has_flip = bool(c.has_flip) and not ground
        out = [ground, has_flip, bool(c.is_jumping), bool(c.is_flipping)]
        if self.include_flip_window:
            from RocketSim import RLConst
            untimed = has_flip and not c.has_jumped
            remain = (np.clip(1 - c.air_time_since_jump / RLConst.DOUBLEJUMP_MAX_DELAY,
                              0, 1) if has_flip and not untimed else 0)
            out += [remain, untimed]
        return f32(out)

    def from_sim(self, agent, state, match: MatchContext):
        """RLGym v2 GameState -> same observations. 1v1 only."""
        if len(state.cars) != 2:
            raise ValueError("This observation schema supports 1v1 only")
        c = state.cars[agent]
        other = next(v for k, v in state.cars.items() if k != agent)
        orange = c.team_num == 1
        sign = INVERT if orange else np.ones(3, dtype=np.float32)

        def car(c):
            p = c.physics
            return Car(f32(p.position) * sign, f32(p.linear_velocity) * sign,
                       f32(p.angular_velocity) * sign, f32(p.forward) * sign,
                       f32(p.right) * sign, f32(p.up) * sign,
                       f32([c.boost_amount / 100]), self._sim_mechanics(c),
                       f32([c.is_demoed]),
                       f32([np.clip(c.demo_respawn_timer / 3, 0, 1)]))

        b = state.ball
        ball = Ball(f32(b.position) * sign, f32(b.linear_velocity) * sign,
                    f32(b.angular_velocity) * sign)
        own, enemy = match.blue_score, match.orange_score
        if orange:
            own, enemy = enemy, own
        env = f32([match.seconds_remaining, match.is_overtime, match.ball_has_been_hit,
                   own, enemy, own - enemy, match.kickoff])
        timers = f32(state.boost_pad_timers)[self._pad_order()]
        if orange:
            timers = timers[::-1]
        return self.build_obs(car(c), car(other), ball, env, timers / self.cooldown)

    @staticmethod
    def flatten(objects):
        return cat(*objects)


def make_rlgym_obs_builder(builder, match_provider):
    """match_provider(state, shared_info) must return a MatchContext.
    Keep match bookkeeping in an RLGym SharedInfoProvider, not in this adapter.
    """
    from rlgym.api import ObsBuilder

    class RLGymObsBuilder(ObsBuilder):
        def get_obs_space(self, agent):
            return "real", builder.obs_dim

        def reset(self, agents, initial_state, shared_info):
            pass

        def build_obs(self, agents, state, shared_info):
            match = match_provider(state, shared_info)
            return {a: builder.flatten(builder.from_sim(a, state, match))
                    for a in agents}

    return RLGymObsBuilder()
