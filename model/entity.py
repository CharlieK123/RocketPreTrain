"""The entity transformer fitted to the game. main.Model treats all of its five tokens alike, as a language model treats words.
Here everything knows what it is:

- Each entity has its own queries, keys, values and feed-forward network.
- Where the ball will be in 0.25 to 2 seconds are five tokens that the others read. Nothing is worked out for them, because they
  come from the ball's physics (model/sight.py).
- The own car also asks the 34 boost pads one by one, in every block, and not only one token for all of them.
- The last block works on the own car alone, and the move is read off its token. Nobody would look at the others after it.

It can also be split into an encoder and a decoder. The encoder's blocks work on all entities. The decoder's then work on one token
only, the own car's or a learned one, which asks for what it needs to pick the move (cross-attention). Keys and values of all that it
reads are worked out once, so a block of the decoder costs about a seventh of one of the encoder.

It sees what main.Model(sight=True, fine=True) sees, and is trained and played in the same way.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.modules import MLP
from model.sight import FINE, SIZE, TIMES, Sight

ENTITIES = 5  # own car, game, other car, ball and pads, in this order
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


def heads_of(x, heads):
    """[tokens, rows, size] to [rows, heads, tokens, size / heads]"""
    return x.view(*x.shape[:2], heads, -1).permute(1, 2, 0, 3)


def attention(*layers):
    """The start of nn.MultiheadAttention for queries, keys and values."""
    for layer in layers:
        for one in layer.each:
            nn.init.xavier_uniform_(one.weight, .5 ** .5)
            nn.init.zeros_(one.bias)


class Block(nn.Module):
    def __init__(self, dim, heads, hidden, works, tells=ENTITIES + len(TIMES), slim=1):
        """works: so many tokens, from the first one on, are worked on. tells: so many get keys and values here, by which they are read.
        slim: the entities after own car and game pass feed-forward networks so many times narrower."""
        super().__init__()
        self.heads, self.works, self.wide = heads, works, min(works, 2) if slim > 1 else works
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(size, eps=1e-6) for size in (dim, dim, dim))
        self.query, self.out = Own(works, dim, dim), Own(works, dim, dim)
        attention(self.query)
        if tells:
            self.key, self.value = Own(tells, dim, dim), Own(tells, dim, dim)
            attention(self.key, self.value)
        self.up, self.down = Own(self.wide, dim, hidden), Own(self.wide, hidden, dim)
        if works > self.wide:
            self.thin_up, self.thin_down = Own(works - self.wide, dim, hidden // slim), Own(works - self.wide, hidden // slim, dim)
        self.ask_pads, self.from_pads = nn.Linear(dim, dim // 4), nn.Linear(dim // 2, dim)
        for weight in (*self.from_pads.parameters(), *(one.bias for one in self.out.each)):
            nn.init.zeros_(weight)

    def forward(self, x, pads, path=None, known=None):
        """x [tokens, rows, dim], path [times, rows, dim]: also read. pads: what they show and what they tell, each [rows, heads, pads, size].
        known: keys and values of more that is read, [rows, heads, tokens, size]"""
        worked, z = x[:self.works], self.norm1(x if path is None else torch.cat((x, path)))
        told = [heads_of(layer(z), self.heads) for layer in (self.key, self.value)] if hasattr(self, "key") else known
        if known and told is not known:
            told = [torch.cat(both, 2) for both in zip(known, told)]
        heard = F.scaled_dot_product_attention(heads_of(self.query(z[:self.works]), self.heads), *told)
        seen = F.scaled_dot_product_attention(heads_of(self.ask_pads(self.norm3(worked[:1])), self.heads), *pads)
        seen = self.from_pads(seen.permute(2, 0, 1, 3).flatten(2))
        x = worked + self.out(heard.permute(2, 0, 1, 3).flatten(2)) + F.pad(seen, (0, 0, 0, 0, 0, self.works - 1))
        z = self.norm2(x)
        more = self.down(F.gelu(self.up(z[:self.wide])))
        return x + (torch.cat((more, self.thin_down(F.gelu(self.thin_up(z[self.wide:]))))) if self.works > self.wide else more)


def network(fitted=0, **kind):
    """The one here with these blocks, as remote/ffn_test.py and remote/faster.py try it, or main.Model of this kind."""
    from main import Model
    return EntityModel(blocks=fitted, **kind) if fitted else Model(sight=True, fine=True, **kind)


class EntityModel(nn.Module):
    def __init__(self, action_space=279, width=256, blocks=4, decoder=0, action=False, thinkers=1, slim=1):
        """width: numbers per token. A head of attention has 64 of them.
        blocks: how many. The last one works on the own car alone. Or for each one, how many entities it works on. All are read in each.
                "alone": none, but each entity but the own car passes a feed-forward network of its own once, without having looked at anything.
        decoder: so many blocks come after them, in which one token asks for what the blocks before have left.
        action: that token is a learned one, not the own car's. thinkers: so many tokens ask there, the others learned ones, and also
        each other (Perceiver IO). slim: see Block."""
        super().__init__()
        alone = blocks == "alone"
        works = () if alone else (ENTITIES,) * (blocks - 1) + (1,) if isinstance(blocks, int) else blocks
        if not decoder and (action or thinkers > 1 or works[-1:] != (1,)):
            raise ValueError("The last block has to work on one token alone.")
        self.sight, self.heads = Sight(True), width // 64
        sizes = 26 + FINE[0], 7 + SIZE - sum(PATH), 22 + FINE[1], 9 + FINE[2], 170
        self.encoders = nn.ModuleList(MLP(size, width, width) for size in sizes)
        self.path_up, self.path_down = Own(len(TIMES), 17, width), Own(len(TIMES), width, width)
        self.pads = nn.Sequential(nn.Linear(PAD, width // 4), nn.GELU(), nn.Linear(width // 4, width // 4), nn.GELU(), nn.Linear(width // 4, 3 * width // 4))
        self.blocks = nn.ModuleList(Block(width, self.heads, 4 * width, some, slim=slim) for some in works)
        if alone:
            self.alone_norm, self.alone_up, self.alone_down = nn.LayerNorm(width, eps=1e-6), Own(ENTITIES - 1, width, 4 * width), Own(ENTITIES - 1, 4 * width, width)
        if decoder:
            self.norm, self.key, self.value = nn.LayerNorm(width, eps=1e-6), Own(ENTITIES + len(TIMES), width, width), Own(ENTITIES + len(TIMES), width, width)
            attention(self.key, self.value)
        self.decoder = nn.ModuleList(Block(width, self.heads, 4 * width, thinkers if i < decoder - 1 else 1, tells=thinkers if thinkers > 1 else 0) for i in range(decoder))
        self.action, learned = action, action + thinkers - 1
        if learned:
            self.learned = nn.Parameter(torch.randn(learned, 1, width) / 2)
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
        own, other, ball = (torch.cat(pair, 1) for pair in zip((own, other, ball), closer))
        entities = own, torch.cat((game, moment), 1), other, ball, all_pads
        x = torch.stack([encoder(entity) for encoder, entity in zip(self.encoders, entities)])
        path = torch.cat((path.view(-1, 5, times, 3).transpose(1, 2).flatten(2), distances.view(-1, 2, times).mT), 2)
        path = self.path_down(F.gelu(self.path_up(path.transpose(0, 1))))
        pads = self.pads(pads).view(len(rows), PADS, self.heads, -1).transpose(1, 2)
        pads = pads.split((pads.shape[-1] // 3, 2 * pads.shape[-1] // 3), -1)
        for block in self.blocks:
            worked = block(x, pads, path)
            x = worked if block.works == ENTITIES else torch.cat((worked, x[block.works:]))
        if hasattr(self, "alone_up"):
            x = torch.cat((x[:1], x[1:] + self.alone_down(F.gelu(self.alone_up(self.alone_norm(x[1:]))))))
        if len(self.decoder):
            z = self.norm(torch.cat((x, path)))
            known = [heads_of(layer(z), self.heads) for layer in (self.key, self.value)]
            x = x[:1]
            if hasattr(self, "learned"):
                learned = self.learned.expand(-1, len(rows), -1)
                x = learned if self.action else torch.cat((x, learned))
            for block in self.decoder:
                x = block(x, pads, known=known)
        return self.policy(x[0])


def like(weights):
    """An untrained network of the kind that these weights belong to."""
    def many(start, end):
        return sum(name.startswith(start) and name.endswith(end) for name in weights)
    width, thin = len(weights["encoders.0.fc2.weight"]), weights.get("blocks.0.thin_up.each.0.weight")
    blocks = "alone" if "alone_norm.weight" in weights else tuple(many(f"blocks.{i}.query.", ".weight") for i in range(many("blocks.", ".norm1.weight")))
    thinkers = many("decoder.0.key.", ".weight") or 1
    return EntityModel(len(weights["policy.fc2.weight"]), width, blocks, many("decoder.", ".norm1.weight"), len(weights.get("learned", ())) == thinkers, thinkers, 1 if thin is None else 4 * width // len(thin))
