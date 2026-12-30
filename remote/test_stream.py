"""Tests remote/stream.py against the batches that a training gets without it.

    python remote/test_stream.py
"""
import itertools
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np
import torch

import stream
from all_improvements import Lessons
from bc_loader import PAD_XY, load_action_table
from every_play import KEPT, TOP, Plays
from model.mirror import Mirror


def rows(rng, n, tanks=0):
    """Random ones in the place of a shard's or of Nexto's. In half of them the ball of a kick-off hasn't been touched. Only people's are told of full tanks."""
    return [rng.normal(size=(n, len(KEPT))).astype(np.float16), rng.integers(279, size=(n, TOP)).astype(np.int16), rng.random((n, TOP)).astype(np.float16),
            rng.integers(-1, tanks, size=n).astype(np.int8), rng.integers(-1, 5, size=n), rng.random(n).astype(np.float16)]


class Nexto(Plays):
    def read(self, k, a):
        return self.lessons.kick_offs(rows(np.random.default_rng([self.size, k]), 30 + k % 3, 34 if self is self.lessons else 0))


class People(Lessons):
    lessons = property(lambda self: self)
    read = Nexto.read

    def __init__(self, dice=0, start=0):
        Plays.__init__(self, [], best=True, plans=(True, False), air=False, device="cpu", size=48)
        self.nexto = Nexto([], plans=False, air=False, device="cpu", size=16)
        self.nexto.lessons, self.driven, self.rng = self, rows(np.random.default_rng(0), 500), np.random.default_rng([67, 3, dice, start])
        self.parts = self.nexto.parts = [(k, 0) for k in range(70)]


def usual(begin=0):
    """The batches of two passes as Plays cuts them, both kinds of rows, joined by Lessons. Without the short ones at the end of a pool."""
    one, other = (People(k, round(100 * begin)) for k in range(2))
    people = (batch for epoch, left_out in ((300, begin), (301, 0)) for batch in Plays.__call__(one, epoch, left_out) if len(batch.top1) == 48)
    nexto = (batch for epoch in one.of_nexto(300, begin) for batch in other.nexto(epoch) if len(batch.top1) == 16)
    return list(map(one.joined, people, nexto))


class TestStream(unittest.TestCase):
    def same(self, found, right, turned):
        mirror = Mirror(load_action_table(), PAD_XY)
        for n, (a, b) in enumerate(itertools.zip_longest(found, right)):
            objects, moves, odds = mirror(b.objects, b.topk_ids, b.soft_target_probs, chosen=turned(n))
            for x, y in zip((*a.objects, a.topk_ids, a.topk_probs), (*objects, moves, odds)):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            self.assertTrue(torch.equal(a.top1, moves[:, 0]))

    def turning(self, batches, share):
        """The batches with all or none of their rows turned round."""
        for one in batches.sources:
            one.rng = mock.Mock(random=np.zeros if share else np.ones)
        return batches

    def test_same_batches(self):
        """The rows of Lessons in the same order, over the end of a pass, none or all of them turned round."""
        for share in 0, 1:
            right = usual()
            batches = self.turning(stream.Stream(People(), 3), share)
            self.same(batches(len(right)), right, lambda n: torch.full((64, 1), bool(share)))

    def test_pieces(self):
        """A training in pieces starts in the middle of a pass, and goes on with the whole next one."""
        right = usual(.5)
        self.assertLess(len(right), len(usual()))
        self.same(self.turning(stream.Stream(People(), 3, begin=.5), 0)(len(right)), right, lambda n: torch.zeros((64, 1), dtype=bool))

    def test_half_are_turned(self):
        """About half of the rows whose move has a mirror image, others in each batch, and the same ones for the next network."""
        def balls(batches):
            return torch.stack([batch.objects[2].clone() for batch in batches(80)])
        plain, all_of_them = (balls(self.turning(stream.Stream(People(), 3), share)) for share in (0, 1))
        first, second = (balls(stream.Stream(People(), 3)) for _ in range(2))
        self.assertTrue(torch.equal(first, second))
        can, turned = (all_of_them != plain).any(2), (first != plain).any(2)
        self.assertFalse((turned & ~can).any())
        share = turned.sum(1) / can.sum(1)
        self.assertAlmostEqual(float(share.mean()), .5, delta=.03)
        self.assertGreater(float(share.std()), .02)

    def test_reads_ahead(self):
        """The next rows are read in another thread, before they are needed."""
        readers, there = [], threading.Event()

        def pools():
            for k in range(3):
                readers.append(threading.current_thread())
                if k == 1:
                    there.set()
                yield k
        found = stream.ahead(pools())
        self.assertEqual(next(found), 0)
        self.assertTrue(there.wait(10))
        self.assertEqual([next(found), next(found)], [1, 2])
        self.assertNotIn(threading.current_thread(), readers)


if __name__ == "__main__":
    unittest.main()
