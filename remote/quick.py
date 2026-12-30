"""Fewer calls to the graphics card, which is what a small bot's training and PPO wait for on the PC.

There, a step of BC takes 22 microseconds for every call that it makes, whatever the network's size. Counted calls against the clock
of 043 (3060, Windows, 30 Dec 2026):

    64x2  normal 1,255 calls, 27.9 ms   who scores next 1,955 calls, 42.4 ms   latents 2,106 calls, 45.5 ms
    128x4 normal 1,433 calls, 32.7 ms                                          latents 2,322 calls, 51.8 ms

364 of them only work out the fixed numbers beside each row (model/sight.py), once for each network that looks at a row. In play that's
364 of about 480 for a decision of all matches. everywhere() makes a few kernels of them:

    import faster; missing = faster.bring_triton()      # before PyTorch is imported. Child processes find it as well
    everywhere()                                        # from now on, for every network of this process

The numbers stay the same but for rounding, and so do the names of the weights. small_tests.py measures on each computer what it saves (the part `quick`)
and only uses it where that is more than the time until it's ready.
"""
import torch

from model.sight import Sight


def everywhere():
    """Compiles the part of all networks that has nothing to learn, once for rows of any number. It takes seconds when it's first used."""
    if not hasattr(Sight, "plain"):
        Sight.plain = Sight.forward
        Sight.forward = torch.compile(Sight.plain, dynamic=True)
