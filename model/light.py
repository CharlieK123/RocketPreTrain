"""A lighter network than main.Model, and main.Model with the inputs that make it strong.

A touch is decided by a few units, and inputs divided by 5,120 hardly show those. So both networks here also
get every place and speed magnified 4, 16 and 64 times (with tanh, so far things don't grow), and the goals,
the opponent and the ball as directions and log distance. Small bots of the light kind lose by 1.6 goals per 5
minutes without them.

Light is three wide layers on one row. A row costs it a twelfth of what it costs main.Model. What it isn't meant to
see, usually clock and score, is saved with its weights: in a long training they would tell it which game a row
comes from.
"""
import math

import torch
import torch.nn as nn

from model.modules import MLP, EntityEncoder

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
    def __init__(self, width=1024, action_space=279, unseen=UNSEEN):
        """unseen: the inputs that it gets zeros for, in training and in play."""
        super().__init__()
        size = 234 + 3 * len(GEOMETRY) + 3 * len(DIRECTIONS)
        self.register_buffer("seen", torch.ones(234))
        self.seen[list(unseen)] = 0
        self.register_buffer("mu", torch.zeros(size))
        self.register_buffer("sd", torch.ones(size))
        layers = []
        for i in range(3):
            layers += [nn.Linear(width if i else size, width), nn.LayerNorm(width), nn.GELU()]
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


class MagnifiedEncoder(EntityEncoder):
    """The encoder of main.Model, with more to see of the own car, the opponent and the ball."""

    def __init__(self, dim=256, hidden_size=256):
        super().__init__(dim, hidden_size)
        self.self_encoder = MLP(26 + 3 * 15 + 2 * 3, hidden_size, dim)
        self.opp_encoder = MLP(22 + 3 * 9 + 3, hidden_size, dim)
        self.ball_encoder = MLP(9 + 3 * 9 + 3, hidden_size, dim)

    def forward(self, own, opponent, ball, env, pads):
        with torch.autocast(own.device.type, enabled=False):
            own, opponent, ball = own.float(), opponent.float(), ball.float()
            places = torch.cat([own[:, :9], own[:, 20:26]], 1)
            own = torch.cat([own, magnified(places), direction(own[:, 20:23]), direction(own[:, 23:26])], 1)
            opponent = torch.cat([opponent, magnified(opponent[:, :9]), direction(opponent[:, :3])], 1)
            ball = torch.cat([ball, magnified(ball), direction(ball[:, :3])], 1)
        return super().forward(own, opponent, ball, env, pads)


def magnified_model(action_space=279):
    from main import Model
    model = Model(action_space)
    model.encoder = MagnifiedEncoder()
    return model


def network_of(weights):
    """An untrained network of the kind that these weights belong to."""
    from main import Model
    if "net.0.weight" in weights:
        return Light(len(weights["net.0.weight"]), len(weights["net.9.weight"]))
    actions = len(weights["transformer.policy.fc2.weight"])
    plain = weights["encoder.self_encoder.fc1.weight"].shape[1] == 26
    return Model(actions) if plain else magnified_model(actions)
