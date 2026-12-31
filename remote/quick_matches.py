"""Matches in a small part of the usual time, for comparing networks: all games of a match in one simulator (many_matches.py), and the networks on kernels of our
own (model/card.py).

A bot sees, is told and draws the same as in every scored match "network alone at temperature 0.5" (clean_shards.picking), and physics and inputs are the same too
(test_many_matches.py). Only the dice fall in another way. What isn't counted is how the bots play, only goals. A network without kernels, or a machine without a
graphics card, works as well, only slower.

    book = Book(home / "matches.json", {"a": path, "b": path}, "cuda", workers=8)
    goals, early = book.play([("a", "b"), ...], 256)[0]     # [256, 2] of a and b, and how many of them within 6 seconds of a kick-off

In job 055 these matches said the opposite of the usual ones about the same bots. At every kick-off the simulator had told them that their wheels were in the air, which
no bot has ever learned from, and each made something else of it. So before a result counts, `proven` has to find that our kernels pick on this card what PyTorch would,
and `far_off` that matches of other bots end as they did the usual way.
"""
import json
import multiprocessing
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE.parent), str(HERE)) if p not in sys.path]

import numpy as np

import compare_bots

HEAT = .5  # as clean_shards.COOL: each move is drawn from the odds squared
MOST = 4  # matches at once. Each takes a processor and more than 1 GB, of which the PC has 4 to 9 free
WAYS = RECORDED, SINGLY, PLAIN = "our kernels", "our kernels, each job started on its own", "PyTorch"  # that a network can play in, the fastest first
NEAR, LUCK = 1e-3, 6  # how far off our kernels may be for `sound`: PyTorch's own half precision is 4e-4 off, and moves may come so many times as far from their odds as
#                       chance makes it
ALIKE = "likely", "as last", "as next", "as other", "one move"  # in which ways `draws` compares moves with their odds


def picker(net, cars, device, way=RECORDED, seed=67):
    """A function that draws a move for each of so many rows of inputs. way: one of WAYS. Without a graphics card, or kernels for this network, it's always PyTorch."""
    import torch
    from model.card import Look
    from model.entity import EntityModel

    if way != PLAIN and device == "cuda" and isinstance(net, EntityModel) and not hasattr(net, "learned"):
        look = Look(net, cars, HEAT, half=torch.float16, seed=seed)
        return look.record() if way == RECORDED else look
    dice = torch.Generator(device).manual_seed(seed)

    @torch.inference_mode()
    def pick(rows):
        return torch.multinomial((net(*rows.split(compare_bots.DIMS, -1)).float() / HEAT).softmax(-1), 1, generator=dice)[:, 0]
    return pick


class Player:
    """A bot that drives one car in each of so many games."""

    def __init__(self, path, games, device, seed, way=RECORDED):
        import clean_shards as C
        from tanks import Tanks

        self.bot = C.open_bot("bot", path, device)
        if self.bot.plans != [True, False] or not self.bot.tanks:
            raise ValueError(f"{path.name} isn't a bot that is told of full tanks alone")
        self.tanks, self.device, self.pick = Tanks(self.bot.tanks, seed, device), device, picker(self.bot.model, games, device, way, seed)

    def told(self, seen):
        """What goes into the network."""
        from calm import restarted
        from every_play import tell

        return tell(seen, self.tanks(seen, restarted(seen)), np.full(len(seen), -1), self.bot.good, self.bot.yaw, self.bot.air)

    def __call__(self, seen):
        """seen [games, 234]. Returns the numbers of its moves, still on the graphics card."""
        import torch

        self.rows = torch.from_numpy(self.told(seen)).to(self.device)
        return self.pick(self.rows)


def games_of(players, games, seed, table, steps, watch=None):
    """The goals [games, 2] of both players, and those within 6 seconds of a kick-off. They change sides every other game, as in compare_bots.play.
    watch: is called after each decision with the moves [games, 2] of both players."""
    from many_matches import Matches

    sim, row = Matches(games, seed, table, match=True), np.arange(games)
    side = row[:, None] % 2 ^ [0, 1]  # the car that each player drives
    goals, early, since, moves = np.zeros((games, 2), int), np.zeros((games, 2), int), np.zeros(games, int), np.zeros((games, 2), int)
    for _ in range(steps):
        seen = sim.observe()
        for k, picked in enumerate([player(seen[row, side[:, k]]) for k, player in enumerate(players)]):
            moves[row, side[:, k]] = picked.cpu()
        if watch:
            watch(moves[row[:, None], side])
        sim.step(moves)
        won = sim.scorer[:, None] == side
        goals += won
        early += won & (since < compare_bots.KICKOFF)[:, None]
        since = np.where(won.any(1), 0, since + 1)
    sim.close()
    return goals, early


def shared_out(work, jobs, workers):
    """The results of work(job), each in a process of its own: (name, result) as soon as one is there. jobs: by name. If something fails, most likely for lack of memory,
    the others go on with fewer at once."""
    left, at_once, whole = dict(jobs), min(workers, MOST, len(jobs)), True
    while left:
        pool = ProcessPoolExecutor(at_once, multiprocessing.get_context("spawn"))
        try:
            running = {pool.submit(work, job): name for name, job in left.items()}
            for one in as_completed(running):
                result = one.result()
                del left[running[one]]
                yield running[one], result
        except Exception as error:
            if at_once == 1:
                raise
            if whole:
                print(f"{len(left)} are left, now with fewer at once: {type(error).__name__}: {' '.join(str(error).split())[:200]}", flush=True)
            at_once, whole = at_once // 2, False
        finally:
            pool.shutdown(cancel_futures=True)


def set_up(paths, games, device, seed, way):
    """Both players of a match."""
    import torch

    torch.set_num_threads(1)
    players = [Player(path, games, device, 2 * seed + k, way) for k, path in enumerate(paths)]
    if not np.array_equal(players[0].bot.table, players[1].bot.table):
        raise ValueError("These bots don't have the same moves")
    return players


def one(job):
    """Worker: a match."""
    paths, games, seed, steps, device, way = job
    players = set_up(paths, games, device, seed, way)
    return games_of(players, games, seed, players[0].bot.table, steps)


def draws(odds, moves, before, other):
    """How often moves come that were drawn from these odds [n, moves], less how often they should, and the variance that chance gives it. [2, 4 + moves]: how likely they
    are, and whether they are the same as the last ones, as those of the next game, and as those of the other bot, which only the odds should decide. Then each move."""
    import torch

    moves, before, other = (v.long()[:, None] for v in (moves, before, other))
    square, out = (odds ** 2).sum(1), []
    out.append(((odds.gather(1, moves)[:, 0] - square).sum(), ((odds ** 3).sum(1) - square ** 2).sum()))
    for same in before, moves.roll(-1, 0), other:
        p = odds.gather(1, same)
        out.append((((moves == same).double() - p).sum(), (p * (1 - p)).sum()))
    return torch.cat((torch.tensor(out).T, torch.stack((torch.bincount(moves[:, 0], minlength=odds.shape[1]) - odds.sum(0), (odds * (1 - odds)).sum(0)))), 1)


def lucky(drawn):
    """From sums of `draws` [..., 2, 4 + moves], for each of ALIKE: how much more often than they should such moves came, in units of what chance makes it. Of the single
    moves it's the one that is furthest off, among those that are due often enough. Of the others chance alone can make too much."""
    import torch

    far = drawn[..., 0, :] / drawn[..., 1, :].sqrt()
    single = torch.where(drawn[..., 1, 4:] < 25, 0, far[..., 4:])
    return torch.cat((far[..., :4], single.gather(-1, single.abs().nan_to_num(torch.inf).argmax(-1, keepdim=True))), -1)


def exact(net, rows):
    """How likely each move should be for these rows, by PyTorch in full precision."""
    return (net(*rows.split(compare_bots.DIMS, -1)).float() / HEAT).softmax(-1).double().cpu()


def apart(right, odds):
    """The KL of a decision, on average."""
    return (right * ((right + 1e-12).log() - (odds.double().cpu() + 1e-12).log())).sum(1).mean()


def held(job):
    """Worker: the beginning of a match on our recorded kernels. For each row PyTorch says in full precision how likely each move should be, and the same kernels draw
    once more, each job started on its own. Returns for each bot, or nothing for one without kernels, the first three for both ways of starting them:

    off     how far the odds are from PyTorch's: the KL of a decision, on average
    most    the largest gap in the odds of a move
    luck    what `lucky` says about the moves, by PyTorch's odds
    late    moves that were others once the match had read them
    other   moves that the two ways don't agree on, though they have the same dice
    tried   if one of them isn't sound, the KL for the last rows with other sizes and numbers, to see what is wrong"""
    import torch
    from model.card import Look

    paths, games, seed, steps, device = job
    players = set_up(paths, games, device, seed, RECORDED)
    singly = [picker(player.bot.model, games, device, SINGLY, 2 * seed + k) for k, player in enumerate(players)]
    off, most, late, other = torch.zeros(2, 2, dtype=torch.float64), torch.zeros(2, 2), [0, 0], [0, 0]
    drawn, last = torch.zeros(2, 2, 2, 4 + len(players[0].bot.table), dtype=torch.float64), torch.zeros(2, 2, games, dtype=torch.int64)
    ours = [k for k, player in enumerate(players) if hasattr(player.pick, "odds")]

    @torch.inference_mode()
    def watch(moves):
        now = torch.from_numpy(moves.T.copy()).long()[None].repeat(2, 1, 1)  # [recorded or singly, bot, game]
        for k in ours:
            now[1, k] = singly[k](players[k].rows).cpu()
            late[k] += int((players[k].pick.move.cpu() != now[0, k]).sum())
            other[k] += int((now[1, k] != now[0, k]).sum())
        for k in ours:
            right = exact(players[k].bot.model, players[k].rows)
            for way, look in enumerate((players[k].pick, singly[k])):
                off[k, way] += apart(right, look.odds) / steps
                most[k, way] = torch.maximum(most[k, way], (look.odds.cpu() - right).abs().max())
                drawn[k, way] += draws(right, now[way, k], last[way, k], now[way, 1 - k])
        last.copy_(now)
    games_of(players, games, seed, players[0].bot.table, steps, watch)

    class FullSums(Look):
        """Without the sums in float16 that Look allows."""

        def run(self):
            for one in self.jobs:
                one()

    @torch.inference_mode()
    def tried(k):
        net, rows, out = players[k].bot.model, players[k].rows, {}
        for what, kind, room, half in (("the same", Look, games, torch.float16), ("sums in float32", FullSums, games, torch.float16), ("room for 1,024 rows", Look, 1024, torch.float16),
                                       ("bfloat16", Look, games, torch.bfloat16), ("float32", Look, games, torch.float32)):
            try:
                look = kind(net, room, HEAT, half=half)
                look(rows)
                out[what] = f"{apart(exact(net, rows), look.odds[:games]):.1e}"
            except Exception as error:
                out[what] = type(error).__name__
        return out
    found = [{"off": off[k].tolist(), "most": most[k].tolist(), "luck": luck.tolist(), "late": late[k], "other": other[k]} if k in ours else None for k, luck in enumerate(lucky(drawn))]
    for k in ours:
        found[k]["tried"] = {} if all(sound(found[k])) else tried(k)
    return found


def sound(found):
    """What `held` found about a bot: whether it plays as PyTorch would, on our kernels recorded and with each job started on its own."""
    fine = [off < NEAR and all(abs(one) < LUCK for one in luck) for off, luck in zip(found["off"], found["luck"])]  # neither, if they aren't numbers
    return fine[0] and not found["late"], fine[1]


def proven(bots, games, workers, steps=300, device="cuda"):
    """In which ways all of these bots, paths by name, pick the moves on our kernels that PyTorch would. Says what it finds about each of them."""
    names, seen, fine, wide = list(bots), set(), [], max(map(len, bots)) + 2
    pairs = {pair: ([bots[name] for name in pair], games, seed, steps, device) for seed, pair in enumerate(zip(names[::2], [*names[1::2], names[0]]), 1)}  # an odd one plays the first
    print(f"The first {steps} decisions in each of {games} games, next to PyTorch in full precision. First how far the odds are off, as KL and as the largest gap. Then\n"
          f"how much more often than the odds say moves came that are likely, the same as the last one, as in the next game, as the other bot's, and which single move is\n"
          f"furthest off, all in units of what chance makes it. Up to {LUCK} is fine. Read too early: moves that were others a moment later\n"
          f"{'':{wide + 10}}{'KL':>10}{'gap':>10}" + "".join(f"{what:>10}" for what in ALIKE) + f"{'read too early':>16}", flush=True)
    for pair, two in shared_out(held, pairs, workers):
        for name, one in zip(pair, two):
            if one:
                fine.append(sound(one))
            if name in seen:
                continue
            seen.add(name)
            if not one:
                print(f"{name:{wide}}has no kernels, so PyTorch plays it", flush=True)
                continue
            for way, what in enumerate(("in one job", "singly")):
                print(f"{'' if way else name:{wide}}{what:10}{one['off'][way]:>10.1e}{one['most'][way]:>10.1e}" + "".join(f"{luck:>+10.1f}" for luck in one["luck"][way])
                      + (f"   {one['other']:,} moves are others" if way else f"{one['late']:>16,}"), flush=True)
            if one["tried"]:
                print(f"{'':{wide}}KL in other ways: " + ", ".join(f"{what} {kl}" for what, kl in one["tried"].items()), flush=True)
    return [way for way, all_fine in zip((RECORDED, SINGLY), map(all, zip(*fine))) if all_fine]


def far_off(some):
    """Whether matches say the same as the usual ones did. some: for each the goals a game that the first bot scored more, in the usual match and in this one, and what
    chance makes of the difference. Returns by how many times that they are apart, and whether chance alone can explain it, for the one that is furthest off and for
    all of them together. An average wouldn't do: in job 055 large gaps in both directions left a small one."""
    far, n = [(now - usual) / max(error, 1e-9) for usual, now, error in some], len(some)
    limit = n * (1 - 2 / (9 * n) + 3.09 * (2 / (9 * n)) ** .5) ** 3  # of chi-squared, which chance exceeds once in 1,000 times (Wilson and Hilferty)
    return far, max(map(abs, far)) < 4 and sum(v * v for v in far) < limit


class Book:
    """Matches in a file, so that none is played twice. files: each bot's checkpoint. way: one of WAYS, that the networks play in."""

    def __init__(self, path, files, device, workers, steps=compare_bots.STEPS, way=RECORDED):
        self.path, self.files, self.device, self.workers, self.steps, self.way = path, files, device, workers, steps, way
        self.played = json.loads(path.read_text()) if path.exists() else {}

    def key(self, pair, games):
        return " | ".join([*(self.files[bot].name for bot in pair), str(games), str(self.steps), self.way])

    def play(self, matches, games, tell=lambda pair, goals: None):
        """The goals of each match and the early ones, both [games, 2]. tell: hears of each new match when it's over."""
        jobs = {pair: ([self.files[bot] for bot in pair], games, zlib.crc32(self.key(pair, games).encode()) >> 2, self.steps, self.device, self.way)
                for pair in matches if self.key(pair, games) not in self.played}
        for pair, result in shared_out(one, jobs, self.workers):
            self.played[self.key(pair, games)] = [v.tolist() for v in result]
            self.path.write_text(json.dumps(self.played))
            tell(pair, result[0])
        return [tuple(np.array(v) for v in self.played[self.key(pair, games)]) for pair in matches]
