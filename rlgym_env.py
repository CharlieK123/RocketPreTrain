"""The bot's own game as an RLGym v2 environment: the same inputs, moves and timing as in training and in every scored match.

Every match so far ran in nexto_bc.Match. It drives RLGym's RocketSimEngine by hand, and reinforcement learning tools want
an rlgym.api.RLGym instead. This builds one that gives the same 234 inputs bit for bit (test_rlgym_env.py). What an
environment made of RLGym's own parts would get wrong is set here:

- The engine holds every move back by one tick unless rlbot_delay is False. The bot never had such a delay.
- The simulator numbers four of the 34 boost pads in another order than the rows do, and RLGym's own list has one pad 2 units
  off, which ObservationBuilder refuses. So the pads are matched by their places in the simulator.
- Moves come from the bot's table of 279, not from RLGym's 90, and are held for 8 ticks.
- "The ball has been hit since the kick-off", clock and score aren't part of RLGym's state. Board keeps them.

    env = make_env()
    rows = env.reset()                       # {"blue-0": [234], "orange-0": [234]}
    rows, *_ = env.step({agent: np.array([number of a move]) for agent in env.agents})

An episode ends with a goal, and the next reset goes on with the same game, so clock and score run on. The bot itself
needs more than these rows: every_play.tell hides its own turning, clock and score from it and writes the way to a full
tank there, which tanks.Tanks draws, and moves are drawn from its odds squared. clean_shards.picking does all of that for
one game or many. A row that is kept for learning has to be kept as the bot saw it, with the tank that was drawn.
"""
import numpy as np
from rlgym.api import ActionParser, DoneCondition, ObsBuilder, RewardFunction, RLGym, SharedInfoProvider
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence

from model.observation import MatchContext, ObservationBuilder

TICKS, FPS = 8, 15
AGENTS = "blue-0", "orange-0"


class Board(SharedInfoProvider):
    """Clock, score, and whether the ball has been hit since the kick-off, as nexto_bc.Match keeps them.

    A reset is a kick-off. It goes on with the same game, or begins the next one if that was over."""

    def create(self, info):
        if "board" not in info or info["board"]["over"]:
            info["board"] = {"scores": [0, 0], "remaining": 300., "overtime": False, "over": False, "steps": 0}
        info["board"]["hit"] = False
        return info

    def set_state(self, agents, state, info):
        return info

    def step(self, agents, state, info):
        b = info["board"]
        b["hit"] |= any(car.ball_touches > 0 for car in state.cars.values())
        b["steps"] += 1
        if b["hit"] and not b["overtime"]:
            b["remaining"] = max(0., b["remaining"] - 1 / FPS)
        sudden = b["overtime"]
        if state.goal_scored:
            b["scores"][state.scoring_team] += 1
        if b["remaining"] <= 0 and not b["overtime"]:
            b["over"] = b["scores"][0] != b["scores"][1]
            b["overtime"] = not b["over"]
        b["over"] |= bool(state.goal_scored and sudden) or b["steps"] >= 600 * FPS
        return info


def pad_order(engine, builder):
    """For each pad of a row its number in the simulator."""
    xy = np.array([pad.get_pos().as_tuple()[:2] for pad in engine._arena.get_boost_pads()], np.float32)
    far = np.linalg.norm(builder.pad_xy[:, None] - xy[None], axis=-1)
    order = far.argmin(1)
    if len(np.unique(order)) != 34 or far.min(1).max() > 2.01:
        raise RuntimeError("The simulator's boost pads aren't those of the rows")
    return order


class Rows(ObsBuilder):
    """The 234 inputs of a training row, for both cars."""

    def __init__(self, engine):
        self.builder = ObservationBuilder()
        self.builder._sim_pad_order = pad_order(engine, self.builder)

    def get_obs_space(self, agent):
        return "real", self.builder.obs_dim

    def reset(self, agents, state, info):
        pass

    def build_obs(self, agents, state, info):
        b = info["board"]
        kick_off = not b["hit"] and np.linalg.norm(state.ball.position[:2]) < 20
        now = MatchContext(b["remaining"], b["overtime"], b["hit"], *b["scores"], kick_off)
        return {agent: self.builder.flatten(self.builder.from_sim(agent, state, now)) for agent in agents}


class Moves(ActionParser):
    """A move of the bot's own table, held for 8 ticks."""

    def __init__(self, table):
        self.table = np.asarray(table, np.float32)

    def get_action_space(self, agent):
        return "discrete", len(self.table)

    def reset(self, agents, state, info):
        pass

    def parse_actions(self, actions, state, info):
        return {agent: np.repeat(self.table[int(np.asarray(k).reshape(()))][None], TICKS, 0) for agent, k in actions.items()}


class Goal(DoneCondition):
    """A goal ends an episode, and so does the end of a game."""

    def reset(self, agents, state, info):
        pass

    def is_done(self, agents, state, info):
        return {agent: bool(state.goal_scored) or info["board"]["over"] for agent in agents}


class NoReward(RewardFunction):
    def reset(self, agents, state, info):
        pass

    def get_rewards(self, agents, state, terminated, truncated, info):
        return {agent: 0. for agent in agents}


def make_env(table=None, reward=None):
    if table is None:
        from bc_loader import load_action_table
        table = load_action_table()
    engine = RocketSimEngine(rlbot_delay=False)
    return RLGym(state_mutator=MutatorSequence(FixedTeamSizeMutator(1, 1), KickoffMutator()), obs_builder=Rows(engine),
                 action_parser=Moves(table), reward_fn=reward or NoReward(), transition_engine=engine,
                 termination_cond=Goal(), shared_info_provider=Board())
