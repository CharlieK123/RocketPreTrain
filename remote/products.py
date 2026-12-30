"""The matrix products of model/card.py, each by whatever is fastest on this graphics card: PyTorch's own, or one of triton's kernels.

Once the small jobs are gone, a network's time goes into its products. NVIDIA's cuBLAS, which PyTorch uses, picks a kernel for each of them by the size of the
matrices alone. Here every product tries that, NVIDIA's other library cuBLASLt, and some of triton's on the card itself when it's first needed, in about 0.1
seconds, and keeps the fastest. One whose numbers aren't those of cuBLAS is left out. remote/side_by_side.py measures whether all this is worth it.

    if not broken():
        with Fastest() as fastest:
            look = Look(net, 4096).record()
        print(fastest.said())
"""
import collections
import ctypes
import functools
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.driver import GPUDriver
from triton.backends.nvidia.driver import CudaDriver

sys.path[:0] = [p for p in [str(Path(__file__).resolve().parents[1])] if p not in sys.path]
from model.card import check, driver, load, start

# Rows and columns of the result that a block of threads works out, how much of what is summed up it reads at a time, its warps, and how many reads are under way
KERNELS = (128, 128, 64, 8, 3), (128, 128, 32, 8, 4), (128, 64, 64, 4, 3), (64, 128, 64, 4, 3), (64, 256, 64, 8, 3), (64, 64, 64, 4, 3)
TIMES, OTHER, SAME = 12, "cuBLASLt", .02  # the last: how far a product may be from cuBLAS's
LEFT_OUT = {}  # kernels that failed on this card, and why. They aren't tried again


class Launcher:
    """Starts one of triton's kernels. In the place of the small program in C that triton makes for each of them."""
    KINDS = {"i32": ctypes.c_int32, "i64": ctypes.c_int64, "fp32": ctypes.c_float}

    def __init__(self, source, about):
        if about.global_scratch_size or about.profile_scratch_size:
            raise RuntimeError("This kernel needs memory of its own")
        self.kinds, self.threads, self.shared = list(source.signature.values()), 32 * about.num_warps, about.shared

    def __call__(self, x, y, z, stream, kernel, packed, about, enter, leave, *args):
        held = [ctypes.c_void_p(a.data_ptr()) if kind[0] == "*" else self.KINDS[kind](a) for a, kind in zip(args, self.kinds) if kind != "constexpr"]
        start(ctypes.c_void_p(kernel), (x, y, z), self.threads, [*held, ctypes.c_void_p(), ctypes.c_void_p()], self.shared)  # the last two: no memory of its own


class Driver(CudaDriver):
    """How triton gets its kernels onto the card. Its own way takes a C compiler and Python's headers, for a program to load kernels and one to start each of
    them. The one that it found on the PC couldn't do that (job 051). NVIDIA's driver does it all by itself, as for our own kernels."""

    def __init__(self):
        GPUDriver.__init__(self)
        self.utils, self.launcher_cls = self, Launcher

    def get_device_properties(self, number):
        card, most = ctypes.c_int(), ctypes.c_int()
        check(driver().cuDeviceGet(ctypes.byref(card), number))
        check(driver().cuDeviceGetAttribute(ctypes.byref(most), 97, card))  # the most memory that the threads of a block can share
        return {"max_shared_mem": most.value}

    def load_binary(self, name, code, shared, number):
        (kernel,), most = load(code, name), ctypes.c_int()
        check(driver().cuFuncGetAttribute(ctypes.byref(most), 0, kernel))  # how many threads a block of it can have
        if shared > 48 << 10:
            check(driver().cuFuncSetAttribute(kernel, 8, shared))  # it may share more than is usual
        return True, kernel.value, 0, 0, most.value


OURS = Driver()


@triton.jit
def product(x, w, old, out, alpha, beta, rows, columns, inner, x_next, x_row, x_inner, w_next, w_inner, w_column, old_next, old_row, out_next, out_row,
            ROWS: tl.constexpr, COLUMNS: tl.constexpr, INNER: tl.constexpr, SHORT: tl.constexpr, ADDS: tl.constexpr):
    """out = beta * old + alpha * x @ w. _next, _row and so on: how far it is to the next one in memory. SHORT: sums in float16. ADDS: there is an old."""
    which = tl.program_id(2)
    row, column, some = tl.program_id(0) * ROWS + tl.arange(0, ROWS), tl.program_id(1) * COLUMNS + tl.arange(0, COLUMNS), tl.arange(0, INNER)
    x_at = x + which * x_next + row[:, None] * x_row + some[None, :] * x_inner
    w_at = w + which * w_next + some[:, None] * w_inner + column[None, :] * w_column
    if SHORT:
        total = tl.zeros((ROWS, COLUMNS), dtype=tl.float16)
    else:
        total = tl.zeros((ROWS, COLUMNS), dtype=tl.float32)
    for at in range(0, inner, INNER):
        a = tl.load(x_at, mask=(row[:, None] < rows) & (some[None, :] < inner - at), other=0.0)
        b = tl.load(w_at, mask=(some[:, None] < inner - at) & (column[None, :] < columns), other=0.0)
        if SHORT:
            total += tl.dot(a, b, out_dtype=tl.float16)
        else:
            total += tl.dot(a, b, out_dtype=tl.float32)
        x_at += INNER * x_inner
        w_at += INNER * w_inner
    here = (row[:, None] < rows) & (column[None, :] < columns)
    result = total.to(tl.float32)
    if ADDS:
        result = result * alpha + tl.load(old + which * old_next + row[:, None] * old_row + column[None, :], mask=here, other=0.0).to(tl.float32) * beta
    tl.store(out + which * out_next + row[:, None] * out_row + column[None, :], result.to(out.dtype.element_ty), mask=here)


def by_triton(kernel, x, w, out, old=None, alpha=1, beta=1):
    """A product by one of KERNELS. out and old lie row by row."""
    (many, rows, inner), columns, (r, c, k, warps, stages), way = x.shape, w.shape[2], kernel, triton.runtime.driver
    usual = way._active
    way.set_active(OURS)  # only here: torch.compile starts triton's kernels itself, which works on the PC (job 041)
    try:
        return product[(-(-rows // r), -(-columns // c), many)](
            x, w, old, out, float(alpha), float(beta), rows, columns, inner, *x.stride(), *w.stride(), *((0, 0) if old is None else old.stride()[:2]), *out.stride()[:2],
            ROWS=r, COLUMNS=c, INNER=k, SHORT=x.dtype == torch.float16 and torch.backends.cuda.matmul.allow_fp16_accumulation, ADDS=old is not None, num_warps=warps, num_stages=stages)
    finally:
        way.set_active(usual)


class Fastest:
    """While it's entered, whatever is built out of torch.bmm and torch.baddbmm gets the fastest products. best: for each kind of product what it takes and by
    which kernel."""

    def __init__(self):
        self.best, self.calls = {}, collections.Counter()
        self.usual = torch.bmm, torch.baddbmm

    def __enter__(self):
        torch.bmm, torch.baddbmm = self.bmm, self.baddbmm
        return self

    def __exit__(self, *_):
        torch.bmm, torch.baddbmm = self.usual

    def bmm(self, x, w, *, out=None):
        if out is None:  # not from model/card.py
            return self.usual[0](x, w)
        self.product(self.kernel(x, w, out), x, w, out)

    def baddbmm(self, old, x, w, *, out=None, alpha=1, beta=1):
        if out is None:
            return self.usual[1](old, x, w, beta=beta, alpha=alpha)
        self.product(self.kernel(x, w, out, old, alpha, beta), x, w, out, old, alpha, beta)

    def product(self, kernel, x, w, out, old=None, alpha=1, beta=1):
        """kernel: None for cuBLAS, OTHER, or one of KERNELS."""
        if isinstance(kernel, tuple):
            return by_triton(kernel, x, w, out, old, alpha, beta)
        library = torch.backends.cuda.preferred_blas_library
        usual = library()
        library("cublaslt" if kernel else "cublas")
        try:
            self.usual[0](x, w, out=out) if old is None else self.usual[1](old, x, w, beta=beta, alpha=alpha, out=out)
        finally:
            library(usual)

    def kernel(self, x, w, out, old=None, *factors):
        key = x.dtype, torch.backends.cuda.matmul.allow_fp16_accumulation, tuple(x.shape), w.shape[2], x.stride(2) == 1, w.stride(2) == 1, old is not None
        if key not in self.best:
            took = self.trial(x, w, out, old, *factors)
            self.best[key] = min(took, key=took.get), min(took.values()), took[None]
        self.calls[key] += 1
        return self.best[key][0]

    @torch.no_grad()
    def trial(self, x, w, out, old=None, *factors):
        """What this product takes with each kernel that can do it, on random matrices in its place. Then all is as before."""
        kinds = [None, OTHER, *(kernel for kernel in KERNELS if kernel not in LEFT_OUT and all(v is None or v.stride(2) == 1 for v in (out, old)))]
        kept, took, right = [(v, v.clone()) for v in (x, w, out, old) if v is not None], {}, None
        for v, _ in kept:
            v.normal_()
        if old is not None and old.data_ptr() == out.data_ptr():  # what is tried mustn't add up
            old = out = old.clone()
        begin = out.clone()
        for kernel in kinds:
            try:
                took[kernel] = seconds(lambda: self.product(kernel, x, w, out, old, *factors))
                out.copy_(begin)
                self.product(kernel, x, w, out, old, *factors)
                right = out.clone() if kernel is None else right
                off = far(out, right)
            except Exception as error:
                off = said(error)
            if off:
                took.pop(kernel, None)
                if isinstance(kernel, tuple):
                    LEFT_OUT[kernel] = off
                    print(f"  Without triton's product {kernel}: {off}", flush=True)
        for v, values in kept:
            v.copy_(values)
        return took

    def said(self, most=12):
        """What all products of one run take, and those that take longest. Some product always comes only once in a run."""
        runs, lines, whole = min(self.calls.values()), [], [0, 0]
        for key, (kernel, fastest, usual) in sorted(self.best.items(), key=lambda one: -one[1][2] * self.calls[one[0]]):
            _, _, (many, rows, inner), columns, *_ = key
            times, sums = self.calls[key] // runs, 2 * many * rows * inner * columns / 1e12
            whole = [whole[0] + times * usual, whole[1] + times * fastest]
            lines.append(f"  {f'{times} of {many} x {rows:,} x {inner:,} x {columns:,}':33}{times * usual * 1000:>8.3f} ms, {sums / usual:>4.1f} trillion a second"
                         f"{times * fastest * 1000:>10.3f} ms, {sums / fastest:>4.1f} trillion a second by {kernel or 'cuBLAS'}")
        return f"  Its products take {whole[0] * 1000:.2f} ms by cuBLAS, {whole[1] * 1000:.2f} ms by the fastest. The largest:\n" + "\n".join(lines[:most])


def seconds(work):
    """What one of these takes the card, when it's recorded."""
    work()  # builds the kernel
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(TIMES):
            work()
    graph.replay()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) / (3 * TIMES)


def far(out, right):
    """Nothing if these are the same but for rounding, or by how much they aren't."""
    off = ((out.float() - right.float()).norm() / right.float().norm().clamp_min(1e-9)).item()
    return "" if off < SAME else f"its numbers are {off:.0%} off"


def said(error):
    """An error in one line."""
    return f"{type(error).__name__}: {' '.join(str(error).split())}"[:200]


@functools.lru_cache(None)
def broken():
    """Why triton's products don't work here, or nothing. One small product that no block fits into evenly shows it."""
    try:
        for kind in torch.bfloat16, torch.float16:
            x, w = (torch.randn(2, a, b, device="cuda", dtype=kind) for a, b in ((100, 90), (90, 150)))
            old = torch.randn(2, 100, 150, device="cuda", dtype=kind)
            out = torch.empty_like(old)
            by_triton(KERNELS[-1], x, w, out, old, 2., .5)
            if why := far(out, torch.baddbmm(old, x, w, alpha=2., beta=.5)):
                return why
    except Exception as error:
        return said(error)
    return ""
