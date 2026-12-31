"""Tests remote/products.py as far as that goes without a graphics card: triton's kernels are built for the PC's, and what would be sent to NVIDIA's driver is
written down. No C compiler may be needed for that, because the PC's can't build triton's own launchers (job 051).

    python remote/test_products.py
"""
import ctypes
import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import faster

MISSING = faster.bring_triton()  # before PyTorch is imported

import torch

SIZES = {"64": 8, "32": 4}


class Driver:
    """In the place of NVIDIA's: writes down what it's given."""

    def __init__(self):
        self.names, self.started = [], []

    def cuDeviceGet(self, card, number):
        card._obj.value = number

    def cuDeviceGetAttribute(self, out, which, card):
        out._obj.value = {97: 101376}[which]  # as the PC's card says

    def cuModuleLoadData(self, module, code):
        assert code[:4] == b"\x7fELF"

    def cuModuleGetFunction(self, kernel, module, name):
        self.names.append(name.decode())
        kernel._obj.value = len(self.names)

    def cuFuncGetAttribute(self, out, which, kernel):
        out._obj.value = {0: 1024}[which]

    def cuFuncSetAttribute(self, kernel, which, value):
        assert which == 8 and value <= 101376

    def cuLaunchKernel(self, kernel, *given):
        *sizes, _, pointers, _ = given
        self.started.append((self.names[kernel.value - 1], sizes, pointers))


@unittest.skipIf(MISSING, f"No triton here: {MISSING}")
class Kernels(unittest.TestCase):
    def test_started_as_they_expect_it(self):
        """Every kernel, in both kinds of numbers, with and without something to add, gets the numbers that its code reads."""
        import products as P

        driver, seen, start = Driver(), [], P.start
        fakes = (mock.patch.dict(os.environ, CC="no-such-compiler"), mock.patch("model.card.driver", lambda: driver), mock.patch.object(P, "driver", lambda: driver),
                 mock.patch.object(P, "start", lambda *given: (seen.append(given[3]), start(*given))),
                 mock.patch.object(torch.cuda, "current_stream", lambda: mock.Mock(cuda_stream=0)),
                 mock.patch.multiple(P.OURS, get_current_device=lambda: 0, get_current_stream=lambda device: 0, get_device_capability=lambda device: (8, 6)))
        for fake in fakes:
            fake.start()
            self.addCleanup(fake.stop)
        for rows, columns, *_, warps, _ in P.KERNELS:
            for kind in torch.bfloat16, torch.float16:
                for adds in False, True:
                    with self.subTest(rows=rows, columns=columns, kind=kind, adds=adds):
                        driver.started.clear(), seen.clear()
                        kernel = next(one for one in P.KERNELS if one[:2] == (rows, columns) and one[3] == warps)
                        x, w, out, old = (torch.zeros(3, a, b, dtype=kind) for a, b in ((300, 90), (90, 200), (300, 200), (300, 200)))
                        torch.backends.cuda.matmul.allow_fp16_accumulation = kind == torch.float16
                        built = P.by_triton(kernel, x, w, out, old if adds else None, 2., .5)
                        (name, sizes, pointers), = driver.started
                        self.assertEqual(sizes[:6], [-(-300 // rows), -(-200 // columns), 3, 32 * warps, 1, 1])
                        code = built.asm["ptx"]
                        expected = [SIZES[size] for size in re.findall(r"\.param \.[usf](\d+)", re.search(rf"\.entry {name}\((.*?)\)", code, re.S)[1])]
                        self.assertEqual([ctypes.sizeof(one) for one in seen[0]], expected)
                        tensors = [one.value for one in seen[0] if isinstance(one, ctypes.c_void_p)]
                        self.assertEqual(tensors, [*(v.data_ptr() for v in ((x, w, old, out) if adds else (x, w, out))), None, None])
                        self.assertEqual(ctypes.cast(pointers[0], ctypes.POINTER(ctypes.c_void_p))[0], x.data_ptr())


if __name__ == "__main__":
    unittest.main()
