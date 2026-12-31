"""The batches of a training on our own kernels, for almost nothing.

A batch of Lessons (all_improvements.py) costs the processor some 300 small jobs for the graphics card, and while the next plays are read from disk the card waits. On the
PC that was 5 ms of every step, next to 11 to 19 for the network (job 053). Here the plays lie at a fixed place on the card, and one recorded job picks the rows of a
batch, works out again what was left out of them, tells the plans and turns half of them round. A thread reads the next plays meanwhile.

People's rows and Nexto's come in the order of Lessons. Only the last ones of a pool, too few for a batch, are left out. Which ones are turned round is drawn with the
pool, and which learned kick-offs are among them from the same numbers each time, so all networks learn the very same rows.

    batches = Stream(lessons)
    Optimise(shards=lambda epoch: batches(1000), mirror=False, card=True, ...)     # mirror=False: they come turned round
"""
import copy
import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from bc_loader import PAD_XY, load_action_table
from loader import OBJ_LENGTHS, ObservationBatch
from model.mirror import Mirror


def ahead(pools):
    """The same ones, but the next is made in a thread while the last is used."""
    with ThreadPoolExecutor(1) as thread:
        pools = iter(pools)
        coming = thread.submit(next, pools)
        while True:
            pool = coming.result()
            coming = thread.submit(next, pools)
            yield pool


class Source:
    """Rows of one kind on the card: a pool, the order in which they come, and how far we are in it."""

    def __init__(self, plays, pools, seed):
        self.plays, self.pools, self.rng = plays, ahead(pools), np.random.default_rng(seed)
        self.left = self.room = 0
        self.some, self.at = torch.arange(plays.size, device=plays.device), torch.zeros((), dtype=torch.int64, device=plays.device)

    def fill(self):
        """Brings the next pool when the last one is used up. Returns whether it lies at another place."""
        moved = False
        while not self.left:
            pool, order = next(self.pools)
            n = len(order)
            pool = [torch.from_numpy(v) for v in (*pool, self.rng.random(n) < .5, order)]
            if n > self.room:
                self.room, moved = n + n // 20, True
                self.places = [torch.zeros((self.room, *v.shape[1:]), dtype=v.dtype, device=self.plays.device) for v in pool]
            for place, v in zip(self.places, pool):
                place[:n].copy_(v)
            self.at.zero_()
            self.left = n // self.plays.size
        self.left -= 1
        return moved

    def take(self):
        """The next rows as the pool has them, and which of them are turned round."""
        *pool, order = self.places
        n = order[self.at + self.some]
        self.at += self.plays.size
        return [v[n] for v in pool]


class Stream:
    def __init__(self, lessons, turn=0, recorded=True, begin=0):
        """lessons: with Nexto's rows. turn: another order of all of them for each. recorded: as one job for the graphics card, if there is one.
        begin: the share of the first pass to leave out at its start, for a training in pieces. Each then has the rows that all_improvements.lessons gives it."""
        if lessons.later:
            raise ValueError("The next moves of a row don't come along here")
        people, kick_offs, nexto = (copy.copy(one) for one in (lessons, lessons, lessons.nexto))
        nexto.lessons = kick_offs  # it gets its learned kick-offs from there, in a thread of its own
        start = round(100 * begin)
        people.rng, kick_offs.rng = (np.random.default_rng([67, turn, k, start]) for k in range(2))
        self.lessons, self.mirror = lessons, Mirror(load_action_table(), PAD_XY, lessons.device)
        self.sources = [Source(people, itertools.chain.from_iterable(people.pools(100 * turn + k, 0 if k else begin) for k in itertools.count()), [68, turn, start]),
                        Source(nexto, itertools.chain.from_iterable(map(nexto.pools, lessons.of_nexto(100 * turn, begin))), [69, turn, start])]
        self.out, self.recorded = None, recorded and lessons.device == "cuda"

    def make(self):
        """A batch out of the pools: its inputs in one piece, moves and odds."""
        *rows, turned = map(torch.cat, zip(*(one.take() for one in self.sources)))
        batch = self.lessons.batch(*rows)  # Nexto's rows go through as well. Their plans are none
        objects, moves, odds = self.mirror(batch.objects, batch.topk_ids, batch.soft_target_probs, chosen=turned[:, None])
        return torch.cat(objects, 1), moves, odds

    def renew(self):
        for place, v in zip(self.out, self.make()):
            place.copy_(v)

    def record(self):
        """From now on the processor starts a batch with a single call. Checks that it comes out the same."""
        def back():
            for one, at in zip(self.sources, before):
                one.at.copy_(at)
        before = [one.at.clone() for one in self.sources]
        self.out = [v.clone() for v in self.make()]
        self.run = self.renew
        if self.recorded:
            right, graph = [v.clone() for v in self.out], torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.renew()
            back()
            graph.replay()
            if not all(map(torch.equal, self.out, right)):
                raise RuntimeError("A recorded batch isn't the one that PyTorch makes without recording")
            self.run = graph.replay
        back()

    @torch.no_grad()
    def __call__(self, steps):
        """The next batches. Each lies where the one before it was."""
        for _ in range(steps):
            if any([one.fill() for one in self.sources]):
                self.record()
            self.run()
            rows, moves, odds = self.out
            yield ObservationBatch(rows.split(OBJ_LENGTHS, 1), moves[:, 0], moves, odds, *[None] * 5)
