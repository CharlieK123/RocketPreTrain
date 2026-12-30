"""The ways to go faster that remote/faster.py measures. CUDA graphs and torch.compile's kernels need a graphics card and aren't run here."""
import collections
import contextlib
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from faster import bring_triton
from ffn_test import DECODERS, DEEPER
from loader import OBJ_LENGTHS
from main import Model
from model.light import network_of
from model.muon import as_one, orthogonal


class Copies(TorchDispatchMode):
    """Counts what a CUDA graph can't hold: copies from the processor's memory, and numbers that the processor asks for."""

    def __init__(self):
        super().__init__()
        self.seen = collections.Counter()

    def __torch_dispatch__(self, f, types, args=(), kwargs=None):
        out = f(*args, **(kwargs or {}))
        places = {t.device.type for t in tree_leaves((args, kwargs, out)) if isinstance(t, torch.Tensor)}
        if "cpu" in places or "local_scalar" in str(f) or "nonzero" in str(f):
            self.seen[str(f)] += 1
        return out


class TestFaster(unittest.TestCase):
    def test_nothing_from_the_processor(self):
        # Tensors without numbers stand in for the card's. PyTorch for Windows from PyPI can't even pretend to have one of those,
        # and autocast doesn't know them
        with mock.patch("torch.autocast", lambda *_, **__: contextlib.nullcontext()):
            objects = [torch.zeros(4, n, device="meta") for n in OBJ_LENGTHS]
            for kind in {}, {"ffn": "own"}, {"ffn": "own", "blocks": 2}:
                net = Model(sight=True, fine=True, **kind).to("meta")
                net(*objects)  # the constants of model/sight.py get there once
                fresh = AssertionError("A pass makes a tensor of numbers from the processor")
                with Copies() as copies, mock.patch("torch.tensor", side_effect=fresh), mock.patch("torch.Tensor.new_tensor", side_effect=fresh):
                    self.assertEqual(net(*objects).shape, (4, 279))
                self.assertFalse(copies.seen, kind)

    def test_muon_in_one_go(self):
        torch.manual_seed(1)
        updates = [torch.randn(size) for size in ((8, 32), (32, 8), (12, 12), (9, 20))]
        for one, update in zip(as_one(updates), updates):
            torch.testing.assert_close(one, orthogonal(update[None])[0], atol=1e-4, rtol=1e-4)

    def test_blocks(self):
        for kind in {"blocks": 2}, {"blocks": 3, "ffn": "own"}, {"ffn": "split"}, {"blocks": 5, "ffn": "first3"}:
            net = Model(sight=True, fine=True, **kind)
            again = network_of(net.state_dict())
            again.load_state_dict(net.state_dict())
            self.assertEqual(len(again.transformer.blocks), kind.get("blocks", 8))

    @unittest.skipUnless(sys.platform == "win32", "PyTorch for Linux brings triton along")
    def test_triton(self):
        why = bring_triton()
        print(why or "triton is there", flush=True)
        self.assertTrue(not why or "no triton is known" in why, why)

    def test_runs(self):
        out = subprocess.run([sys.executable, str(HERE / "faster.py"), "--device", "cpu", "--seconds", "0", "--warm", "2", "--rows", "32", "--ways",
                              "as it is", "plain attention", "Muon in one go"], capture_output=True, text=True, timeout=1500)
        print(out.stdout, out.stderr, flush=True)
        self.assertEqual(out.returncode, 0)
        self.assertNotIn("doesn't run here", out.stdout)
        self.assertNotIn("ANOTHER LOSS", out.stdout)
        self.assertIn("own FFNs, 2 blocks", out.stdout)

    def test_decoders(self):
        out = subprocess.run([sys.executable, str(HERE / "faster.py"), "--device", "cpu", "--seconds", "0", "--warm", "2", "--rows", "32", "--decoders"],
                             capture_output=True, text=True, timeout=1500)
        print(out.stdout, out.stderr, flush=True)
        self.assertEqual(out.returncode, 0)
        lines = [line for line in out.stdout.splitlines() if "M" in line and line.endswith(" h")]
        self.assertEqual(len(lines), len(DECODERS) + len(DEEPER))
        self.assertNotIn(" - ", out.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
