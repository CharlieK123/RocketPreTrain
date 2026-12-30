"""The entity transformer fitted to the game. main.Model treats all of its five tokens alike, as a language model treats words.
Here everything knows what it is:

- Each entity has its own queries, keys, values and feed-forward network.
- Where the ball will be in 0.25 to 2 seconds are five tokens that the others read. Nothing is worked out for them, because they
  come from the ball's physics (model/sight.py).
- The own car also asks the 34 boost pads one by one, in every block, and not only one token for all of them.
- The last block works on the own car alone, and the move is read off its token. Nobody would look at the others after it.

It sees what main.Model(sight=True, fine=True) sees, and is trained and played in the same way.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.modules import MLP
from model.sight import FINE, SIZE, TIMES, Sight

ENTITIES = 5  # own car, other car, ball, game and pads
PATH = 5 * 3 * len(TIMES), 2 * len(TIMES)  # the first numbers of model/sight.py: five kinds of place for each time, and two distances
PADS, PAD = 34, 15


class Own(nn.Module):
    """A linear layer of its own for each of n tokens."""

    def __init__(self, n, size, out):
        super().__init__()
        self.each = nn.ModuleList(nn.Linear(size, out) for _ in range(n))

    def forward(self, x):
        """x [n, rows, size]"""
        return torch.baddbmm(torch.stack([one.bias for one in self.each])[:, None], x, torch.stack([one.weight for one in self.each]).mT)


def look_at(pads):
    """What a small network needs to steer to a pad, from the 170 numbers of a row that tell of all of them [n, 34, 15]."""
    pads = pads.reshape(len(pads), PADS, -1)
    place = pads[..., 2:]
    far = place.norm(dim=-1, keepdim=True)
    return torch.cat([pads, torch.tanh(4 * place), torch.tanh(16 * place), place / far.clamp_min(1e-4), torch.log(far + .01)], -1)


class Block(nn.Module):
    def __init__(self, dim, heads, hidden, works):
        """works: so many entities, from the first one on, are worked on. All of them and the ball's path are read."""
        super().__init__()
        self.heads, self.works, tokens = heads, works, ENTITIES + len(TIMES)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(size, eps=1e-6) for size in (dim, dim, dim))
        self.query, self.out = Own(works, dim, dim), Own(works, dim, dim)
        self.key, self.value = Own(tokens, dim, dim), Own(tokens, dim, dim)
        for layer in (self.query, self.key, self.value):
            for one in layer.each:
                nn.init.xavier_uniform_(one.weight, .5 ** .5)  # as nn.MultiheadAttention draws them
        self.up, self.down = Own(works, dim, hidden), Own(works, hidden, dim)
        self.ask_pads, self.from_pads = nn.Linear(dim, dim // 4), nn.Linear(dim // 2, dim)
        for weight in (*self.from_pads.parameters(), *(one.bias for layer in (self.query, self.key, self.value, self.out) for one in layer.each)):
            nn.init.zeros_(weight)

    def split(self, x):
        """[tokens, rows, size] to [rows, heads, tokens, size / heads]"""
        return x.view(*x.shape[:2], self.heads, -1).permute(1, 2, 0, 3)

    def forward(self, x, path, pads):
        """x [entities, rows, dim], path [times, rows, dim], pads: what they show and what they tell, each [rows, heads, pads, size]"""
        worked, z = x[:self.works], self.norm1(torch.cat((x, path)))
        heard = F.scaled_dot_product_attention(*(self.split(part) for part in (self.query(z[:self.works]), self.key(z), self.value(z))))
        seen = F.scaled_dot_product_attention(self.split(self.ask_pads(self.norm3(worked[:1]))), *pads)
        seen = self.from_pads(seen.permute(2, 0, 1, 3).flatten(2))
        x = worked + self.out(heard.permute(2, 0, 1, 3).flatten(2)) + F.pad(seen, (0, 0, 0, 0, 0, self.works - 1))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


def network(fitted=0, **kind):
    """The one here with so many blocks, as remote/ffn_test.py and remote/faster.py try it, or main.Model of this kind."""
    from main import Model
    return EntityModel(blocks=fitted) if fitted else Model(sight=True, fine=True, **kind)


class EntityModel(nn.Module):
    def __init__(self, action_space=279, width=256, blocks=4):
        """width: numbers per token. A head of attention has 64 of them. blocks: with the last one, that only works on the own car."""
        super().__init__()
        self.sight = Sight(True)
        sizes = 26 + FINE[0], 22 + FINE[1], 9 + FINE[2], 7 + SIZE - sum(PATH), 170
        self.encoders = nn.ModuleList(MLP(size, width, width) for size in sizes)
        self.path_up, self.path_down = Own(len(TIMES), 17, width), Own(len(TIMES), width, width)
        self.pads = nn.Sequential(nn.Linear(PAD, width // 4), nn.GELU(), nn.Linear(width // 4, width // 4), nn.GELU(), nn.Linear(width // 4, 3 * width // 4))
        self.blocks = nn.ModuleList(Block(width, width // 64, 4 * width, ENTITIES if i < blocks - 1 else 1) for i in range(blocks))
        self.policy = MLP(width, 2 * width, action_space)

    def scale_to(self, rows):
        """Mean and spread of all it sees, from some training rows [n, 234]."""
        self.sight.scale_to(rows)
        return self

    def forward(self, *objects):
        rows, times = torch.cat(objects, -1), len(TIMES)
        with torch.no_grad(), torch.autocast(rows.device.type, enabled=False):  # half precision is too coarse for places
            pads = look_at(rows[:, 64:].float())
        own, other, ball, game, all_pads, path, distances, moment, *closer = self.sight(rows).split((26, 22, 9, 7, 170, *PATH, SIZE - sum(PATH), *FINE), 1)
        entities = *(torch.cat(pair, 1) for pair in zip((own, other, ball), closer)), torch.cat((game, moment), 1), all_pads
        x = torch.stack([encoder(entity) for encoder, entity in zip(self.encoders, entities)])
        path = torch.cat((path.view(-1, 5, times, 3).transpose(1, 2).flatten(2), distances.view(-1, 2, times).mT), 2)
        path = self.path_down(F.gelu(self.path_up(path.transpose(0, 1))))
        pads = self.pads(pads).view(len(rows), PADS, self.blocks[0].heads, -1).transpose(1, 2)
        pads = pads.split((pads.shape[-1] // 3, 2 * pads.shape[-1] // 3), -1)
        for block in self.blocks:
            x = block(x, path, pads)
        return self.policy(x[0])
