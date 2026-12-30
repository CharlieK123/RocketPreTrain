"""Matches in a small part of the usual time, for comparing networks: all games of a match in one simulator (many_matches.py), and the networks on kernels of our
own (model/card.py).

A bot sees, is told and draws the same as in every scored match "network alone at temperature 0.5" (clean_shards.picking), and physics and inputs are the same too
(test_many_matches.py). Only the dice fall in another way. What isn't counted is how the bots play, only goals. A network without kernels, or a machine without a
graphics card, works as well, only slower.

    book = Book(home / "matches.json", {"a": path, "b": path}, "cuda", workers=8)
    goals, early = book.play([("a", "b"), ...], 256)[0]     # [256, 2] of a and b, and how many of them within 6 seconds of a kick-off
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


def picker(net, cars, device, kernels=True):
    """A function that draws a move for each of so many rows of inputs. kernels: on ours, where there are some for this network."""
    import torch
    from model.card import Look
    from model.entity import EntityModel

    if kernels and device == "cuda" and isinstance(net, EntityModel):
        return Look(net, cars, HEAT, half=torch.float16).record()

    @torch.inference_mode()
    def pick(rows):
        return torch.multinomial((net(*rows.split(compare_bots.DIMS, -1)).float() / HEAT).softmax(-1), 1)[:, 0]
    return pick


class Player:
    """A bot that drives one car in each of so many games."""

    def __init__(self, path, games, device, seed, kernels=True):
        import clean_shards as C
        from tanks import Tanks

        self.bot = C.open_bot("bot", path, device)
        if self.bot.plans != [True, False] or not self.bot.tanks:
            raise ValueError(f"{path.name} isn't a bot that is told of full tanks alone")
        self.tanks, self.device, self.pick = Tanks(self.bot.tanks, seed, device), device, picker(self.bot.model, games, device, kernels)

    def told(self, seen):
        """What goes into the network."""
        from calm import restarted
        from every_play import tell

        return tell(seen, self.tanks(seen, restarted(seen)), np.full(len(seen), -1), self.bot.good, self.bot.yaw, self.bot.air)

    def __call__(self, seen):
        """seen [games, 234]. Returns the numbers of its moves, still on the graphics card."""
        import torch

        return self.pick(torch.from_numpy(self.told(seen)).to(self.device))


def games_of(players, games, seed, table, steps):
    """The goals [games, 2] of both players, and those within 6 seconds of a kick-off. They change sides every other game, as in compare_bots.play."""
    from many_matches import Matches

    sim, row = Matches(games, seed, table, match=True), np.arange(games)
    side = row[:, None] % 2 ^ [0, 1]  # the car that each player drives
    goals, early, since, moves = np.zeros((games, 2), int), np.zeros((games, 2), int), np.zeros(games, int), np.zeros((games, 2), int)
    for _ in range(steps):
        seen = sim.observe()
        for k, picked in enumerate([player(seen[row, side[:, k]]) for k, player in enumerate(players)]):
            moves[row, side[:, k]] = picked.cpu()
        sim.step(moves)
        won = sim.scorer[:, None] == side
        goals += won
        early += won & (since < compare_bots.KICKOFF)[:, None]
        since = np.where(won.any(1), 0, since + 1)
    sim.close()
    return goals, early


def one(job):
    """Worker: a match."""
    import torch

    paths, games, seed, steps, device, kernels = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    players = [Player(path, games, device, 2 * seed + k, kernels) for k, path in enumerate(paths)]
    if not np.array_equal(players[0].bot.table, players[1].bot.table):
        raise ValueError("These bots don't have the same moves")
    return games_of(players, games, seed, players[0].bot.table, steps)


class Book:
    """Matches in a file, so that none is played twice. files: each bot's checkpoint. kernels: whether the networks play on ours."""

    def __init__(self, path, files, device, workers, steps=compare_bots.STEPS):
        self.path, self.files, self.device, self.workers, self.steps, self.kernels = path, files, device, workers, steps, True
        self.played = json.loads(path.read_text()) if path.exists() else {}

    def key(self, pair, games):
        return " | ".join([*(self.files[bot].name for bot in pair), str(games), str(self.steps), *["without kernels"] * (not self.kernels)])

    def play(self, matches, games, tell=lambda pair, goals: None):
        """The goals of each match and the early ones, both [games, 2]. tell: hears of each new match when it's over."""
        left = [pair for pair in dict.fromkeys(matches) if self.key(pair, games) not in self.played]
        for tries, at_once in enumerate((min(self.workers, MOST), 2, 1)):
            if not left:
                break
            pool = ProcessPoolExecutor(min(at_once, len(left)), multiprocessing.get_context("spawn"))
            try:
                jobs = {pool.submit(one, ([self.files[bot] for bot in pair], games, zlib.crc32(self.key(pair, games).encode()) >> 2, self.steps, self.device, self.kernels)): pair
                        for pair in left}
                for job in as_completed(jobs):
                    self.played[self.key(jobs[job], games)] = [v.tolist() for v in job.result()]
                    self.path.write_text(json.dumps(self.played))
                    left.remove(jobs[job])
                    tell(jobs[job], job.result()[0])
            except Exception as error:  # most likely out of memory
                if at_once == 1:
                    raise
                if not tries:
                    print(f"{len(left)} matches are left, now with fewer at once: {type(error).__name__}: {' '.join(str(error).split())[:200]}", flush=True)
            finally:
                pool.shutdown(cancel_futures=True)
        return [tuple(np.array(v) for v in self.played[self.key(pair, games)]) for pair in matches]
