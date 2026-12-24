"""Nexto's choice for many stored 1v1 states at once, on the GPU.

Rebuilds the inputs and network of the local nexto package in plain PyTorch. The saved
network is a TorchScript trace fixed to the CPU, one state at a time in nexto_bc.Teacher.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import bc_loader as L

SELF, MATE, OPPONENT, BALL, PAD = range(5)
POS, VEL, FWD, UP, ANG = (slice(i, i + 3) for i in range(5, 20, 3))
BOOST, STATE = 20, slice(21, 24)  # STATE: demolished (or pad ready), wheels down, has flip
# One row per car: position, velocity, forward, up, spin (uu, rad/s), boost 0..1, demolished, wheels down, has flip.
CAR = 19


def mlp(*sizes):
    layers = [m for a, b in zip(sizes, sizes[1:]) for m in (nn.Linear(a, b), nn.ReLU())]
    return nn.Sequential(*layers)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(128, 4, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(128, 512), nn.Linear(512, 128)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(128) for _ in range(3))

    def forward(self, q, kv):
        x = self.norm2(kv)
        q = q + self.attention(self.norm1(q), x, x, need_weights=False)[0]
        return q + self.linear2(F.relu(self.linear1(self.norm3(q))))


class Network(nn.Module):
    """Same layers and parameter names as the saved trace."""

    def __init__(self, table):
        super().__init__()
        self.net = nn.Module()
        earl = self.net.earl = nn.Module()
        earl.query_preprocess, earl.key_value_preprocess = mlp(32, 128, 128), mlp(24, 128, 128)
        earl.blocks = nn.ModuleList((Block(), Block()))
        self.net.output = nn.Module()
        self.net.output.net = mlp(8, 32, 32, 32)
        self.net.output.emb_convertor = nn.Linear(128, 32)
        self.register_buffer("table", torch.as_tensor(table, dtype=torch.float32), persistent=False)

    def forward(self, q, kv):
        earl, output = self.net.earl, self.net.output
        q, kv = earl.query_preprocess(q), earl.key_value_preprocess(kv)
        for block in earl.blocks:
            q = block(q, kv)
        return output.emb_convertor(F.relu(q[:, 0])) @ output.net(self.table).T


class BatchTeacher:
    def __init__(self, teacher, device):
        """teacher: a loaded nexto_bc.Teacher, for its weights, action table and pad positions."""
        self.device, self.table = torch.device(device), teacher.table
        self.net = Network(teacher.table)
        self.net.load_state_dict(teacher.actor.state_dict(), strict=True)
        self.net.to(self.device).eval()
        pads = np.asarray(teacher.obs._boost_locations, np.float32)
        far = np.linalg.norm(pads[:, None, :2] - L.PAD_XY[None], axis=-1)
        self.pad_order = far.argmin(1)
        if len(set(self.pad_order)) != 34 or far.min(1).max() > 3:
            raise RuntimeError("Cannot match Nexto's boost pads to the shard order")
        self.pads = self.tensor(pads)
        self.norm = self.tensor([1.] * 5 + [2300] * 6 + [1] * 6 + [5.5] * 3 + [1] * 4)
        self.invert = self.tensor([1] * 5 + [-1, -1, 1] * 5 + [1] * 4)
        self.swap = [SELF, OPPONENT, MATE, *range(3, 24)]

    def tensor(self, x):
        return torch.as_tensor(np.asarray(x, np.float32), device=self.device)

    def inputs(self, cars, ball, pads_ready, previous):
        """cars [N,2,19], ball [N,9], pads_ready [N,34] in shard order, previous controls [N,2,8]."""
        cars, ball, previous = self.tensor(cars), self.tensor(ball), self.tensor(previous)
        n = len(cars)
        world = cars.new_zeros(n, 37, 24)
        world[:, 0, MATE] = world[:, 1, OPPONENT] = 1
        world[:, :2, POS.start:] = cars
        world[:, 2, BALL] = 1
        world[:, 2, POS], world[:, 2, VEL], world[:, 2, ANG] = ball[:, :3], ball[:, 3:6], ball[:, 6:]
        world[:, 3:, PAD] = 1
        world[:, 3:, POS] = self.pads
        world[:, 3:, BOOST] = .12 + .88 * (self.pads[:, 2] > 72)
        world[:, 3:, STATE.start] = self.tensor(pads_ready)[:, self.pad_order]
        queries, entities = [], []
        for k in (0, 1):
            kv = (world if k == 0 else (world * self.invert)[..., self.swap]) / self.norm
            kv[:, k, SELF] = 1
            me = kv[:, k].clone()
            kv[..., POS] -= me[:, None, POS]
            yaw = torch.atan2(me[:, FWD.start], me[:, FWD.start + 1])[:, None, None]
            x, y = kv[..., 5:20:3].clone(), kv[..., 6:20:3].clone()
            kv[..., 5:20:3] = yaw.cos() * x - yaw.sin() * y
            kv[..., 6:20:3] = yaw.sin() * x + yaw.cos() * y
            queries.append(torch.cat((me, previous[:, k]), -1)[:, None])
            entities.append(kv)
        return torch.cat(queries), torch.cat(entities)

    @torch.inference_mode()
    def logits(self, *states):
        """[N, 2, 90], for both cars."""
        z = self.net(*self.inputs(*states))
        if not torch.isfinite(z).all():
            raise RuntimeError("Non-finite Nexto logits")
        return z.reshape(2, -1, len(self.table)).transpose(0, 1)

    def choose(self, *states, beta, generator):
        """One action per car, drawn as Nexto draws its own at this beta (nexto_bc.Teacher.decide)."""
        scale = np.log((1 + beta) / (1 - beta)) / np.log(3)
        p = (self.logits(*states) * scale).softmax(-1)
        return torch.multinomial(p.reshape(-1, p.shape[-1]), 1, generator=generator).reshape(-1, 2).cpu().numpy()


def from_rows(rows, mechanics):
    """Stored FP16 rows and mechanics to cars, ball and pads_ready, as the training observation sees them."""
    a, m = L.fix_orientation(rows.astype(np.float32)), mechanics.astype(np.float32)
    cars = np.empty((len(a), 2, CAR), np.float32)
    for k, o in enumerate((10, 36)):
        c, f = a[:, o:o + 26], m[:, 13 * k:13 * k + 13]
        cars[:, k] = np.c_[c[:, :3], c[:, 3:6] / 10, c[:, 9:12], c[:, 15:18], c[:, 6:9] / 1000, c[:, 18] / 255,
                           c[:, 24], f[:, 0], np.maximum(f[:, 0], f[:, 1])]
    return cars, np.c_[a[:, :3], a[:, 3:6] / 10, a[:, 6:9] / 1000], m[:, 26:] == 0


def from_state(state, pad_order):
    """One live GameState, in the same form."""
    cars = [np.r_[c.physics.position, c.physics.linear_velocity, c.physics.forward, c.physics.up,
                  c.physics.angular_velocity, c.boost_amount / 100, c.is_demoed, c.on_ground, c.has_flip]
            for c in state.cars.values()]
    b = state.ball
    pads = np.asarray(state.boost_pad_timers)[pad_order] == 0
    return np.array(cars)[None], np.r_[b.position, b.linear_velocity, b.angular_velocity][None], pads[None]
