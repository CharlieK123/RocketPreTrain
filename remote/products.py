"""The matrix products of model/card.py, each by whatever is fastest on this graphics card: PyTorch's own, or one of triton's kernels.

Once the small jobs are gone, a network's time goes into its products. NVIDIA's cuBLAS, which PyTorch uses, picks a kernel for each of them by the size of the
matrices alone. Here every product tries that, NVIDIA's other library cuBLASLt, and some of triton's on the card itself when it's first needed, in about 0.1
seconds, and keeps the fastest. remote/side_by_side.py measures whether that is worth it.

    with Fastest() as fastest:
        look = Look(net, 4096).record()
    print(fastest.said())
"""
import collections
import time

import torch
import triton
import triton.language as tl

# Rows and columns of the result that a block of threads works out, how much of what is summed up it reads at a time, its warps, and how many reads are under way
KERNELS = (128, 128, 64, 8, 3), (128, 128, 32, 8, 4), (128, 64, 64, 4, 3), (64, 128, 64, 4, 3), (64, 256, 64, 8, 3), (64, 64, 64, 4, 3)
TIMES, OTHER = 12, "cuBLASLt"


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
    """A product by one of KERNELS."""
    (many, rows, inner), columns, (r, c, k, warps, stages) = x.shape, w.shape[2], kernel
    if out.stride(2) != 1 or old is not None and old.stride(2) != 1:
        raise ValueError("The results of triton's products lie row by row")
    product[(-(-rows // r), -(-columns // c), many)](
        x, w, old, out, float(alpha), float(beta), rows, columns, inner, *x.stride(), *w.stride(), *((0, 0) if old is None else old.stride()[:2]), *out.stride()[:2],
        ROWS=r, COLUMNS=c, INNER=k, SHORT=x.dtype == torch.float16 and torch.backends.cuda.matmul.allow_fp16_accumulation, ADDS=old is not None, num_warps=warps, num_stages=stages)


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
            if old is not None and old.data_ptr() == out.data_ptr():  # what is tried mustn't be added to it
                old = out = old.clone()
            took = {kernel: seconds(lambda: self.product(kernel, x, w, out, old, *factors)) for kernel in (None, OTHER, *KERNELS)}
            self.best[key] = min(took, key=took.get), min(took.values()), took[None]
        self.calls[key] += 1
        return self.best[key][0]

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
    """What one of these takes the card, when it's recorded. Forever if it can't do it, for example for want of memory in a block."""
    try:
        work()  # builds the kernel
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(TIMES):
                work()
        graph.replay()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / (3 * TIMES)
    except Exception as error:
        print(f"A product is left out: {error!r}"[:300], flush=True)
        return float("inf")
