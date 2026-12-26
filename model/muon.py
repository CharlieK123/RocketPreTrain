"""Muon (Keller Jordan, 2024) for the weight matrices and AdamW for everything else, in one optimiser.

A step of momentum points mostly along a few directions of a weight matrix. Muon makes all of them equally long, so
rare directions are learned as fast as common ones. A step is 0.2 * sqrt(longer side) of the matrix, as in Moonlight
(2025), so the learning rate means about what it means for AdamW, but may be 10 times as high.
"""
import math
from collections import defaultdict

import torch
import torch.nn.functional as F


def orthogonal(update, steps=5):
    """Roughly the nearest matrices with all directions equally long, by Newton-Schulz steps. update [n, rows, columns]."""
    wide = update if update.shape[1] <= update.shape[2] else update.mT
    x = wide / (wide.norm(dim=(1, 2), keepdim=True) + 1e-7)
    if x.is_cuda:  # on some processors PyTorch for Windows dies of an illegal instruction in half precision
        x = x.to(torch.bfloat16)
    for _ in range(steps):
        square = x @ x.mT
        x = 3.4445 * x + (-4.7750 * square + 2.0315 * square @ square) @ x
    x = x if wide is update else x.mT
    return x.to(update.dtype)


def as_one(updates):
    """The same for matrices of all shapes in one go. Each is filled up with zeros to the size of the largest, which changes
    neither its norm nor anything in the steps: rows and columns of zeros stay zeros."""
    wide = [u if u.shape[0] <= u.shape[1] else u.mT for u in updates]
    rows, columns = (max(u.shape[k] for u in wide) for k in (0, 1))
    x = orthogonal(torch.stack([F.pad(u, (0, columns - u.shape[1], 0, rows - u.shape[0])) for u in wide]))
    x = [one[:u.shape[0], :u.shape[1]] for one, u in zip(x.unbind(), wide)]
    return [one if w is u else one.mT for one, w, u in zip(x, wide, updates)]


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-2, momentum=.95, weight_decay=.01, betas=(.9, .999), eps=1e-8, one_go=False):
        """weight_decay: only for the matrices. betas and eps: only for the rest.
        one_go: turn the matrices of all shapes together. More arithmetic, but a tenth of the calls, so a card that waits for
        the processor is faster with it. The result is the same but for rounding."""
        self.one_go = one_go
        params = list(params)
        both = [[p for p in params if (p.ndim == 2) == matrices] for matrices in (True, False)]
        super().__init__([{"params": group, "matrices": matrices} for group, matrices in zip(both, (True, False)) if group],
                         dict(lr=lr, momentum=momentum, weight_decay=weight_decay, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            for p in params:
                if not self.state[p]:
                    self.state[p].update(step=torch.zeros(()), **{k: torch.zeros_like(p) for k in (["mean"] if group["matrices"] else ["mean", "square"])})
                self.state[p]["step"] += 1
            if params:
                (self.turn if group["matrices"] else self.adam)(params, [p.grad for p in params], group)

    def turn(self, params, grads, group):
        means, momentum, lr = [self.state[p]["mean"] for p in params], group["momentum"], group["lr"]
        torch._foreach_mul_(means, momentum)
        torch._foreach_add_(means, grads)
        updates = torch._foreach_add(grads, means, alpha=momentum)
        torch._foreach_mul_(params, 1 - lr * group["weight_decay"])
        if self.one_go:
            torch._foreach_add_(params, torch._foreach_mul(as_one(updates), [-lr * .2 * math.sqrt(max(p.shape)) for p in params]))
            return
        alike = defaultdict(list)  # matrices of one shape go through together, which a GPU does much faster
        for p, update in zip(params, updates):
            alike[p.shape].append((p, update))
        for shape, pairs in alike.items():
            same, updates = zip(*pairs)
            torch._foreach_add_(list(same), list(orthogonal(torch.stack(updates)).unbind()), alpha=-lr * .2 * math.sqrt(max(shape)))

    def adam(self, params, grads, group):
        means, squares = ([self.state[p][k] for p in params] for k in ("mean", "square"))
        (one, two), step = group["betas"], int(self.state[params[0]]["step"])
        torch._foreach_lerp_(means, grads, 1 - one)
        torch._foreach_mul_(squares, two)
        torch._foreach_addcmul_(squares, grads, grads, 1 - two)
        size = torch._foreach_sqrt(torch._foreach_div(squares, 1 - two ** step))
        torch._foreach_add_(size, group["eps"])
        torch._foreach_addcdiv_(params, means, size, -group["lr"] / (1 - one ** step))
