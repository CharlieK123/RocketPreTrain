"""A lighter network than main.Model.

Three wide layers on one row, so a row costs it a twelfth of what it costs main.Model. A touch is decided by a
few units, and inputs divided by 5,120 hardly show those to so plain a network. So it also gets every place and
speed magnified 4, 16 and 64 times (with tanh, so far things don't grow), and the goals, the opponent and the ball
as directions and log distance. Without them small bots lose by 1.6 goals per 5 minutes. Small copies of main.Model
gain nothing from them.

What it isn't meant to see, usually clock and score, is saved with its weights: in a long training they would tell
it which game a row comes from.
"""
import math

import torch
import torch.nn as nn

GEOMETRY = [*range(0, 9), *range(20, 35), *range(48, 57)]  # of the 234 inputs: places, speeds, turn rates
DIRECTIONS = 20, 23, 26, 48  # own goal, their goal, opponent, ball: ahead, right, up as seen from the car
UNSEEN = [57, 58, 60, 61, 62, 63]  # clock, overtime, scores, kick-off


def magnified(places):
    return torch.tanh(torch.cat([4 * places, 16 * places, 64 * places], 1))


def direction(place):
    """Angle to the side, angle up and log distance of a place given as ahead, right, up."""
    forward, right, up = place.unbind(1)
    flat = torch.sqrt(forward ** 2 + right ** 2 + 1e-8)
    return torch.stack([torch.atan2(right, forward) / math.pi,
                        torch.atan2(up, flat) / (math.pi / 2),
                        torch.log(torch.sqrt(flat ** 2 + up ** 2) + .01)], 1)


class Light(nn.Module):
    SIZE = 234 + 3 * len(GEOMETRY) + 3 * len(DIRECTIONS)  # numbers that features gives for a row

    def __init__(self, width=1024, action_space=279, unseen=UNSEEN):
        """unseen: the inputs that it gets zeros for, in training and in play."""
        super().__init__()
        self.register_buffer("seen", torch.ones(234))
        self.seen[list(unseen)] = 0
        self.register_buffer("mu", torch.zeros(self.SIZE))
        self.register_buffer("sd", torch.ones(self.SIZE))
        layers = []
        for i in range(3):
            layers += [nn.Linear(width if i else self.SIZE, width), nn.LayerNorm(width), nn.GELU()]
        self.net = nn.Sequential(*layers, nn.Linear(width, action_space))

    def features(self, x):
        x = x * self.seen
        return torch.cat([x, magnified(x[:, GEOMETRY]), *(direction(x[:, a:a + 3]) for a in DIRECTIONS)], 1)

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


def network_of(weights):
    """An untrained network of the kind that these weights belong to."""
    if "join.weight" in weights:
        from model.history import like
        return like(weights)
    if "net.0.weight" in weights:
        from model.quick import Quick
        width, size = weights["net.0.weight"].shape
        return (Quick if size == Quick.SIZE else Light)(width, len(weights["net.9.weight"]))
    if "path_up.each.0.weight" in weights:
        from model.entity import EntityModel
        return EntityModel(len(weights["policy.fc2.weight"]), len(weights["encoders.0.fc2.weight"]), sum(name.endswith(".norm1.weight") for name in weights),
                           "pads.0.weight" in weights)
    from main import Model
    marks = {"split": "fwd.shared.fc1", "bodies_first": "first.0", "bodies": "fwd.common_up", "own": "fwd.up.0", "corrected": "fwd.up.0.0"}
    ffn = next((kind for kind, name in marks.items() if f"transformer.blocks.0.{name}.weight" in weights), "shared")
    if ffn == "own" and (first := sum(name.endswith("fwd.up.0.weight") for name in weights) - sum(name.endswith("fwd.up.4.weight") for name in weights)):
        ffn = f"first{first}"
    return Model(len(weights["transformer.policy.fc2.weight"]), sight="encoder.sight.mu" in weights,
                 fine=weights["encoder.ball_encoder.fc1.weight"].shape[1] > 9, width=len(weights["encoder.ball_encoder.fc2.weight"]), ffn=ffn,
                 blocks=sum(name.endswith(".norm1.weight") for name in weights),
                 attention="own" if "transformer.blocks.0.att.look.0.weight" in weights else "shared")
