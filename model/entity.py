"""The entity transformer fitted to the game. main.Model treats all of its five tokens alike, as a language model treats words.
Here everything knows what it is:

- Each entity has its own queries, keys, values and feed-forward network.
- How cars, ball and goals stand to each other goes straight into the attention. For each pair a small network turns place, speed
  and pose of one, as the other sees it, into more or less attention and into something to tell.
- Where the ball will be in 0.25 to 2 seconds are five tokens that the others read. Nothing is worked out for them, because they
  come from the ball's physics (model/sight.py).
- With pads=True the own car also asks the 34 boost pads one by one, in every block, and not only one token for all of them.
- The last block works on the own car alone, and the move is read off its token. Nobody would look at the others after it.

It sees what main.Model(sight=True, fine=True) sees, and is trained and played in the same way.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.modules import MLP
from model.sight import FAR, FAST, FIELD, FINE, GOAL, SIZE, TIMES, Sight, constant, distance, dot, unit

ENTITIES = 5  # own car, other car, ball, game and pads
PATH = 5 * 3 * len(TIMES), 2 * len(TIMES)  # the first numbers of model/sight.py: five kinds of place for each time, and two distances
PADS, PAD = 34, 15
PAIRS = (0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (2, 0), (2, 1), (2, 3)  # who asks whom. The goals belong to the game's token
PAIR = 23


class Own(nn.Module):
    """A linear layer of its own for each of n tokens."""

    def __init__(self, n, size, out):
        super().__init__()
        self.each = nn.ModuleList(nn.Linear(size, out) for _ in range(n))

    def forward(self, x):
        """x [n, rows, size]"""
        return torch.baddbmm(torch.stack([one.bias for one in self.each])[:, None], x, torch.stack([one.weight for one in self.each]).mT)


def seen_by_each_other(x):
    """How the second of each pair stands to the first, from rows [n, 234]: [pairs, n, 23]. A car sees it from where it stands and
    points, the ball along the field's axes. Of the goals it's both, first the other side's."""
    def turn(axes, v):
        return torch.einsum("nij,nj->ni", axes, v)

    def on_field(v):
        return torch.einsum("nij,ni->nj", mine, v)

    nose, roof = x[:, 9:12], x[:, 12:15]
    mine = torch.stack([nose, torch.linalg.cross(roof, nose), roof], 1)
    its_nose, its_roof = on_field(x[:, 35:38]), on_field(x[:, 38:41])
    its = torch.stack([its_nose, torch.linalg.cross(its_roof, its_nose), its_roof], 1)
    here = 1 - x[:, 46:47]  # 0 while the other car is demolished
    me, speed = x[:, :3] * constant(FIELD, x.dtype, x.device), on_field(x[:, 3:6]) * FAST
    nothing, level = torch.zeros_like(me), torch.eye(3, dtype=x.dtype, device=x.device).expand(len(x), 3, 3)
    entities = ((me, speed, mine, nose, roof),
                (me + on_field(x[:, 26:29]) * FAR, speed + on_field(x[:, 29:32]) * FAST, its, its_nose, its_roof),
                (me + on_field(x[:, 48:51]) * FAR, speed + on_field(x[:, 51:54]) * FAST, level, nothing, nothing))
    goals = [constant((GOAL[0], side * GOAL[1], GOAL[2]), x.dtype, x.device) for side in (1, -1)]
    out = []
    for i, (place, speed, axes, _, _) in enumerate(entities):
        for j, (there, its_speed, _, its_nose, its_roof) in enumerate(entities):
            if i == j:
                continue
            way, faster = there - place, its_speed - speed
            near = turn(axes, way) / FAR
            seen = torch.cat([near, torch.tanh(4 * near), torch.tanh(16 * near), turn(axes, unit(way)), distance(way), turn(axes, faster) / FAST,
                              dot(faster, unit(way)) / FAST, turn(axes, its_nose), turn(axes, its_roof)], 1)
            out.append(seen * here if 1 in (i, j) else seen)
        ways = [goal - place for goal in goals]
        seen = [torch.cat([turn(axes, way) / FAR, torch.tanh(4 * turn(axes, way) / FAR), turn(axes, unit(way)), distance(way)], 1) for way in ways]
        seen = torch.cat([*seen, dot(unit(ways[0]), speed) / FAST, nothing[:, :2]], 1)
        out.append(seen * here if i == 1 else seen)
    return torch.stack(out)


def look_at(pads):
    """What a small network needs to steer to a pad, from the 170 numbers of a row that tell of all of them [n, 34, 15]."""
    pads = pads.reshape(len(pads), PADS, -1)
    place = pads[..., 2:]
    far = place.norm(dim=-1, keepdim=True)
    return torch.cat([pads, torch.tanh(4 * place), torch.tanh(16 * place), place / far.clamp_min(1e-4), torch.log(far + .01)], -1)


class Block(nn.Module):
    def __init__(self, dim, heads, hidden, works, pads):
        """works: so many entities, from the first one on, are worked on. All of them and the ball's path are read."""
        super().__init__()
        self.heads, self.works, tokens = heads, works, ENTITIES + len(TIMES)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(dim, eps=1e-6) if there else None for there in (True, True, pads))
        self.query, self.out = Own(works, dim, dim), Own(works, dim, dim)
        self.key, self.value = Own(tokens, dim, dim), Own(tokens, dim, dim)
        for layer in (self.query, self.key, self.value):
            for one in layer.each:
                nn.init.xavier_uniform_(one.weight, .5 ** .5)  # as nn.MultiheadAttention draws them
        self.up, self.down = Own(works, dim, hidden), Own(works, hidden, dim)
        self.lean, self.tell = nn.Linear(dim // 2, heads), nn.Linear(dim // 2, dim)
        self.ask_pads, self.from_pads = (nn.Linear(dim, dim // 4), nn.Linear(dim // 2, dim)) if pads else (None, None)
        for weight in (*self.lean.parameters(), *self.tell.parameters(), *(self.from_pads.parameters() if pads else ()), *(one.bias for layer in (self.query, self.key, self.value, self.out) for one in layer.each)):
            nn.init.zeros_(weight)
        self.register_buffer("pairs", torch.tensor([i * tokens + j for i, j in PAIRS if i < works]), persistent=False)

    def split(self, x):
        """[tokens, rows, size] to [rows, heads, tokens, size / heads]"""
        return x.view(*x.shape[:2], self.heads, -1).permute(1, 2, 0, 3)

    def forward(self, x, path, pairs, pads):
        """x [entities, rows, dim], path [times, rows, dim], pairs [pairs, rows, dim / 2]. pads: what they show and what they tell,
        each [rows, heads, pads, size]"""
        worked, pairs = x[:self.works], pairs[:len(self.pairs)]
        z = self.norm1(torch.cat((x, path)))
        query, key, value = (self.split(part) for part in (self.query(z[:self.works]), self.key(z), self.value(z)))
        scores = query @ key.mT / key.shape[-1] ** .5  # [rows, heads, entities, tokens]
        scores = scores.flatten(2).index_add(2, self.pairs, self.lean(pairs).permute(1, 2, 0).to(scores.dtype)).view_as(scores)
        share = scores.float().softmax(-1).to(value.dtype)
        told = share.flatten(2).index_select(2, self.pairs)[..., None] * self.split(self.tell(pairs))  # [rows, heads, pairs, size]
        told = told.unflatten(2, (-1, 3)).sum(3)  # each asks three others
        heard = share @ value + F.pad(told, (0, 0, 0, self.works - told.shape[2]))
        x = worked + self.out(heard.permute(2, 0, 1, 3).flatten(2))
        if pads:
            seen = F.scaled_dot_product_attention(self.split(self.ask_pads(self.norm3(worked[:1]))), *pads)
            x = x + F.pad(self.from_pads(seen.permute(2, 0, 1, 3).flatten(2)), (0, 0, 0, 0, 0, self.works - 1))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


def network(fitted=0, **kind):
    """The one here with so many blocks, as remote/ffn_test.py and remote/faster.py try it, or main.Model of this kind."""
    from main import Model
    return EntityModel(blocks=fitted, pads=True) if fitted else Model(sight=True, fine=True, **kind)


class EntityModel(nn.Module):
    def __init__(self, action_space=279, width=256, blocks=4, pads=False):
        """width: numbers per token. A head of attention has 64 of them. blocks: with the last one, that only works on the own car.
        pads: the own car asks them one by one."""
        super().__init__()
        self.sight = Sight(True)
        sizes = 26 + FINE[0], 22 + FINE[1], 9 + FINE[2], 7 + SIZE - sum(PATH), 170
        self.encoders = nn.ModuleList(MLP(size, width, width) for size in sizes)
        self.path_up, self.path_down = Own(len(TIMES), 17, width), Own(len(TIMES), width, width)
        self.pair_in, self.pair_out = Own(len(PAIRS), PAIR, width // 2), nn.Linear(width // 2, width // 2)
        self.register_buffer("pair_mu", torch.zeros(len(PAIRS), 1, PAIR))
        self.register_buffer("pair_sd", torch.ones(len(PAIRS), 1, PAIR))
        self.pads = nn.Sequential(nn.Linear(PAD, width // 4), nn.GELU(), nn.Linear(width // 4, width // 4), nn.GELU(), nn.Linear(width // 4, 3 * width // 4)) if pads else None
        self.blocks = nn.ModuleList(Block(width, width // 64, 4 * width, ENTITIES if i < blocks - 1 else 1, pads) for i in range(blocks))
        self.policy = MLP(width, 2 * width, action_space)

    def scale_to(self, rows):
        """Mean and spread of all it sees, from some training rows [n, 234]."""
        self.sight.scale_to(rows)
        with torch.no_grad():
            pairs = seen_by_each_other(rows.float())
            self.pair_mu.copy_(pairs.mean(1, keepdim=True))
            self.pair_sd.copy_(pairs.std(1, keepdim=True).clamp_min(1e-2))
        return self

    def forward(self, *objects):
        rows, times = torch.cat(objects, -1), len(TIMES)
        with torch.no_grad(), torch.autocast(rows.device.type, enabled=False):  # half precision is too coarse for places
            pairs = (seen_by_each_other(rows.float()) - self.pair_mu) / self.pair_sd
            pads = look_at(rows[:, 64:].float()) if self.pads else None
        own, other, ball, game, all_pads, path, distances, moment, *closer = self.sight(rows).split((26, 22, 9, 7, 170, *PATH, SIZE - sum(PATH), *FINE), 1)
        entities = *(torch.cat(pair, 1) for pair in zip((own, other, ball), closer)), torch.cat((game, moment), 1), all_pads
        x = torch.stack([encoder(entity) for encoder, entity in zip(self.encoders, entities)])
        path = torch.cat((path.view(-1, 5, times, 3).transpose(1, 2).flatten(2), distances.view(-1, 2, times).mT), 2)
        path = self.path_down(F.gelu(self.path_up(path.transpose(0, 1))))
        pairs = F.gelu(self.pair_out(F.gelu(self.pair_in(pairs))))
        if self.pads:
            pads = self.pads(pads).view(len(rows), PADS, self.blocks[0].heads, -1).transpose(1, 2)
            pads = pads.split((pads.shape[-1] // 3, 2 * pads.shape[-1] // 3), -1)
        for block in self.blocks:
            x = block(x, path, pairs, pads)
        return self.policy(x[0])
