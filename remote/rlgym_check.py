"""Does a bot see and do the same in an RLGym environment as in the matches it was scored in? No training, a few minutes.

The newest finished bot plays against itself twice at once: in nexto_bc.Match, where all matches ran, and in an rlgym.api.RLGym
environment (rlgym_env.py), with the same kick-offs and the same luck. After every decision all 234 inputs of both cars
must be the same to the last bit, and so must both moves, the boost plan included. Overtime comes up because some games
start close to their end. After a demolition both start again from a kick-off, because the simulator draws by itself where
the car comes back.

On Windows the simulator isn't repeatable: two arenas with the same start and the same moves drift apart after about one
kick-off in 17, two Matches as often as two environments or one of each (150 kick-offs of each pair on GitHub's Windows
machines, never on Linux). The first difference is up to 0.01. When that happens, the inputs that Match's own code makes of
the environment's state still have to be the same to the last bit, and both start again from a kick-off.

    python remote/rlgym_check.py                       the newest bot of all_improvements.py
    python remote/rlgym_check.py --bot checkpoint.pt
"""
import argparse
import random
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
SHORT = 5.  # seconds on the clock of a game that starts close to its end
DRIFTS = 1 / 300  # of the decisions, five times what Windows has by itself. Another timing or physics would drift at once


def side_by_side(players, table, decisions, seed):
    """players: for the match and for the environment two functions each, from a row [1, 234] to controls [1, 8]. Returns counts.

    "drifted": decisions at which the two simulators were no longer the same. Their rows count as same if both codes make
    the same ones of the environment's state."""
    from nexto_bc import AGENTS, Match
    from rlgym_env import make_env

    number = {move.tobytes(): i for i, move in enumerate(np.asarray(table, np.float32) + 0)}
    c = dict.fromkeys(("rows", "same rows", "moves", "same moves", "goals", "games", "rows in overtime", "rows with a demolished car", "drifted"), 0)
    match, kick_off = None, seed * 10 ** 6
    for step in range(decisions):
        if match is None:
            match, env = Match(), make_env(table)
            random.seed(kick_off)
            match.new_game()
            random.seed(kick_off)
            rows, demolished = env.reset(), [False, False]
            if step % 2 == 0:
                match.remaining = env.shared_info["board"]["remaining"] = SHORT
                rows = env.obs_builder.build_obs(AGENTS, env.state, env.shared_info)
        one, two = match.observation(), np.stack([rows[agent] for agent in AGENTS])
        drifted = (one.view(np.uint32) != two.view(np.uint32)).any()
        if drifted:
            match.state = env.state
            one = match.observation()
        c["drifted"] += int(drifted)
        c["rows"] += 2
        c["same rows"] += int((one.view(np.uint32) == two.view(np.uint32)).all(1).sum())
        c["rows in overtime"] += 2 * int(two[0, 58] > 0)
        c["rows with a demolished car"] += int((two[:, 46] > 0).sum())
        moves = [np.concatenate([act(x[k:k + 1].copy()) for k, act in enumerate(who)]).astype(np.float32) for who, x in zip(players, (one, two))]
        c["moves"] += 2
        c["same moves"] += int((moves[0] == moves[1]).all(1).sum())
        kick_off += 1  # the engine's kick-off places come from Python's own random numbers
        random.seed(kick_off)
        match.step(moves[0])
        rows, _, ended, _ = env.step({agent: np.array([number[(move + 0).tobytes()]]) for agent, move in zip(AGENTS, moves[1])})
        if any(ended.values()):
            c["goals"] += int(env.state.goal_scored)
            random.seed(kick_off)
            if match.done:
                c["games"] += 1
                match.new_game()
                random.seed(kick_off)
            rows = env.reset()
        now = [car.is_demoed for car in env.state.cars.values()]
        if drifted or any(before and not after for before, after in zip(demolished, now)):
            match = None
        demolished = now
    return c


def same(c):
    return c["same rows"] == c["rows"] and c["same moves"] == c["moves"] and c["drifted"] <= 2 + DRIFTS * c["rows"] / 2


def whole_bot(path, seed, device="cpu"):
    """Two players of one bot for the match and two for the environment, with the same luck, and its table of moves."""
    from clean_shards import COOL, open_bot, picking

    bot = open_bot("mix", path, device)
    return [[picking(bot, COOL, seed + k, wait=False).act for k in (0, 1)] for _ in range(2)], bot.table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bot", type=Path)
    p.add_argument("--decisions", type=int, default=9000)
    args = p.parse_args()
    import torch

    if args.bot is None:
        from retrain_v4 import find_data
        for path in sorted(find_data().parent.glob("checkpoint_v4_*-mean_*.pt"), key=lambda f: -f.stat().st_mtime):
            if "tanks" in torch.load(path, map_location="cpu", weights_only=True, mmap=True):
                args.bot = path
                break
        else:
            sys.exit("STOPPED: no bot of all_improvements.py is here. Name one with --bot.")
    print(f"{args.bot.name}, " + ", ".join(f"{name} {version(name)}" for name in ("rocketsim", "rlgym-api", "rlgym-rocket-league")), flush=True)
    c = side_by_side(*whole_bot(args.bot, 67), args.decisions, 67)
    for what, count in c.items():
        print(f"  {what:28s} {count:,}")
    if not same(c):
        sys.exit("STOPPED: the environment isn't the same as the matches. Don't train in it.")
    print("Every input and every move is the same, to the last bit.")


if __name__ == "__main__":
    main()
