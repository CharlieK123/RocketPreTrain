"""Fast unit test of collection and batching; no Nexto weights or GPU required."""
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

# Allow the dataset test to run without PyTorch. Real runtime needs torch.
if importlib.util.find_spec("torch") is None:
    torch = types.ModuleType("torch")
    torch.inference_mode = lambda: lambda fn: fn
    torch.set_num_threads = lambda n: None
    torch.manual_seed = lambda n: None
    torch.nn = types.ModuleType("torch.nn")
    torch.nn.functional = types.ModuleType("torch.nn.functional")
    sys.modules.update({"torch": torch, "torch.nn": torch.nn, "torch.nn.functional": torch.nn.functional})

import nexto_bc as bc


class FakeTeacher:
    def __init__(self, package):
        self.table = np.arange(90, dtype=np.float32)[:, None] * np.ones((1, 8), np.float32)

    def decide(self, state, previous, beta=1.0):
        return np.array([state, state + 1])


class FakeMatch:
    def new_game(self):
        self.state = 0
        self.previous = np.zeros((2, 8), np.float32)
        self.done = False

    def observation(self):
        return np.stack([np.full(sum(bc.DIMS), self.state + i, np.float32) for i in range(2)])

    def step(self, controls, audit=False):
        np.testing.assert_array_equal(controls[:, 0], [self.state, self.state+1])
        self.state += 2
        self.previous = controls
        self.done = self.state == 6
        self.audit_demo_ticks = 0
        return np.ones(2, dtype=bool)

    def close(self):
        pass


class TestCollection(unittest.TestCase):
    def test_demo_audit(self):
        controls = np.zeros((2, 8), np.float32)
        stale = types.SimpleNamespace(**dict.fromkeys(bc.FIELDS, 1))
        current = types.SimpleNamespace(**dict.fromkeys(bc.FIELDS, 0))
        states = [types.SimpleNamespace(is_demoed=False, last_controls=current),
                  types.SimpleNamespace(is_demoed=True, last_controls=stale)]
        self.assertEqual(bc.verify_applied_controls(states, controls), 1)
        states[1].is_demoed = False
        with self.assertRaises(AssertionError):
            bc.verify_applied_controls(states, controls)

    def test_demo_filter_keeps_live_car(self):
        class DemoMatch(FakeMatch):
            def step(self, controls, audit=False):
                valid = super().step(controls, audit)
                if self.state == 2:
                    valid[1] = False
                return valid
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            with patch.object(bc, "Teacher", FakeTeacher), patch.object(bc, "Match", DemoMatch):
                bc.collect_part((root, root, "train", 0, 10, 123, .95))
            path = root / "train/part_0000"
            x, y = bc.check_part(path, 10)
            np.testing.assert_array_equal(x[:, 0], y)
            np.testing.assert_array_equal(y, np.tile([0, 2, 3, 4, 5], 2))
            self.assertEqual(json.loads((path/"complete.json").read_text())["demo_rows_excluded"], 2)

    def test_exact_alignment_and_cache(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            job = (root, root, "train", 0, 12, 123, .95)
            with patch.object(bc, "Teacher", FakeTeacher), patch.object(bc, "Match", FakeMatch):
                self.assertEqual(bc.collect_part(job), ("train", 0, 12))
                self.assertEqual(bc.collect_part(job), ("train", 0, 12))
            path = root / "train/part_0000"
            x, y = bc.check_part(path, 12)
            np.testing.assert_array_equal(x[:, 0], y)
            np.testing.assert_array_equal(y, np.tile(np.arange(6), 2))
            self.assertEqual(json.loads((path/"complete.json").read_text())["games_started"], 2)
            for shuffle in (False, True):
                batches = list(bc.batches([(x, y)], 5, shuffle, 0))
                self.assertEqual(sum(len(y) for _, y in batches), 12)
                for obs, ids in batches:
                    np.testing.assert_array_equal(obs[:, 0], ids)


if __name__ == "__main__":
    unittest.main()
