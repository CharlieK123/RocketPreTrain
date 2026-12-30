"""Fewer calls to the graphics card, which is what a small bot's training and PPO wait for on the PC.

There, a step of BC takes 22 microseconds for every call that it makes, whatever the network's size. Counted calls against the clock
of 043 (3060, Windows, 30 Dec 2026):

    64x2  normal 1,255 calls, 27.9 ms   who scores next 1,955 calls, 42.4 ms   latents 2,106 calls, 45.5 ms
    128x4 normal 1,433 calls, 32.7 ms                                          latents 2,322 calls, 51.8 ms

364 of them only work out the fixed numbers beside each row (model/sight.py), once for each network that looks at a row. In play that's
364 of about 480 for a decision of all matches. quick() makes a few kernels of them:

    import faster; missing = faster.bring_triton()      # before PyTorch is imported. Child processes find it as well
    quick(agent, teacher)                               # after .to(device). A deepcopy or a loaded bot has to be made quick again

The numbers stay the same but for rounding, and so do the names of the weights. How much time it wins isn't measured yet.
"""
from model.sight import Sight


def quick(*networks):
    """Compiles the part of these networks that has nothing to learn, for rows of any number. It takes seconds when it's first used."""
    for network in networks:
        for part in network.modules():
            if isinstance(part, Sight):
                part.compile(dynamic=True)
