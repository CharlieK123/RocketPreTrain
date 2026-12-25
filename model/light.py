"""A lighter network than main.Model: three wide layers on one row, with the geometry shown at several scales.

A touch is decided by a few units, and inputs divided by 5,120 hardly show those. So the network also gets
every place and speed magnified 4, 16 and 64 times (with tanh, so far things don't grow), and the goals, the
opponent and the ball as directions and log distance. One row costs a twelfth of what it costs main.Model.
It never sees the clock and the score: in a long training they would tell it which game a row comes from.
"""
import math

import torch
import torch.nn as nn

GEOMETRY = [*range(0, 9), *range(20, 35), *range(48, 57)]  # of the 234 inputs: places, speeds, turn rates
DIRECTIONS = 20, 23, 26, 48  # own goal, their goal, opponent, ball: ahead, right, up as seen from the car
UNSEEN = [57, 58, 60, 61, 62, 63]  # clock, overtime, scores, kick-off


class Light(nn.Module):
    def __init__(self, width=1024, action_space=279):
        super().__init__()
        size = 234 + 3 * len(GEOMETRY) + 3 * len(DIRECTIONS)
        self.register_buffer("mu", torch.zeros(size))
        self.register_buffer("sd", torch.ones(size))
        layers = []
        for i in range(3):
            layers += [nn.Linear(width if i else size, width), nn.LayerNorm(width), nn.GELU()]
        self.net = nn.Sequential(*layers, nn.Linear(width, action_space))

    @staticmethod
    def features(x):
        x = x.clone()
        x[:, UNSEEN] = 0
        g = x[:, GEOMETRY]
        parts = [x, torch.tanh(4 * g), torch.tanh(16 * g), torch.tanh(64 * g)]
        for a in DIRECTIONS:
            forward, right, up = x[:, a], x[:, a + 1], x[:, a + 2]
            flat = torch.sqrt(forward ** 2 + right ** 2 + 1e-8)
            parts.append(torch.stack([torch.atan2(right, forward) / math.pi,
                                      torch.atan2(up, flat) / (math.pi / 2),
                                      torch.log(torch.sqrt(flat ** 2 + up ** 2) + .01)], 1))
        return torch.cat(parts, 1)

    @torch.no_grad()
    def scale_to(self, rows):
        """Mean and spread of the inputs, from some training rows [n, 234]. Call it once, before training."""
        x = self.features(rows.float())
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(1e-2))
        return self

    def forward(self, *objects):
        with torch.autocast(objects[0].device.type, enabled=False):  # 64 times a rounding error would show
            x = (self.features(torch.cat(objects, -1).float()) - self.mu) / self.sd
        return self.net(x)
