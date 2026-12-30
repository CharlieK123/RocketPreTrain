"""The entity transformer fitted to the game. main.Model treats all of its five tokens alike, as a language model treats words.
Here everything knows what it is:

- Each entity has its own queries, keys, values and feed-forward network.
- Where the ball will be in 0.25 to 2 seconds (model/sight.py) belongs to the cars, not to the game: each knows by how much it would miss it.
- The token of the pads knows how to get to each of them. No pad is a token of its own.
- The last block works on the own car alone, and the move is read off its token. Nobody would look at the others after it.

It can also be split into an encoder and a decoder. The encoder's blocks work on all entities. The decoder's then work on one token
only, the own car's or a learned one, which asks for what it needs to pick the move (cross-attention). Keys and values of all that it
reads are worked out once, so a block of the decoder costs about a seventh of one of the encoder.

Such a decoder can also write several moves in a row (moves=4), one for each decision, as a language model writes words: each token knows
the moves before it. In play the first is all that's needed, and costs the same as without the others.

It sees what main.Model(sight=True, fine=True) sees, and is trained and played in the same way.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.modules import MLP
from model.sight import FINE, SIZE, TIMES, Sight

ENTITIES = 5  # own car, game, other car, ball and pads, in this order
PATH = 5 * 3 * len(TIMES), 2 * len(TIMES)  # the first numbers of model/sight.py: five kinds of place for each time, and two distances
PADS = 34


class Own(nn.Module):
    """A linear layer of its own for each of n tokens."""

    def __init__(self, n, size, out):
        super().__init__()
        self.each = nn.ModuleList(nn.Linear(size, out) for _ in range(n))

    def forward(self, x):
        """x [n, rows, size]"""
        return torch.baddbmm(torch.stack([one.bias for one in self.each])[:, None], x, torch.stack([one.weight for one in self.each]).mT)


def look_at(pads):
    """What it takes to steer to each pad, from the 170 numbers of a row that tell of all of them: 15 for each [n, 510]."""
    pads = pads.reshape(len(pads), PADS, -1)
    place = pads[..., 2:]
    far = place.norm(dim=-1, keepdim=True)
    return torch.cat([pads, torch.tanh(4 * place), torch.tanh(16 * place), place / far.clamp_min(1e-4), torch.log(far + .01)], -1).flatten(1)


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
    def __init__(self, dim, heads, hidden, works, tells, writes=False):
        """works: so many tokens, from the first one on, are worked on. tells: so many get keys and values here, by which they are read.
        writes: it can also work on tokens for several moves (write)."""
        super().__init__()
        self.heads, self.works = heads, works
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.query, self.out = Own(works, dim, dim), Own(works, dim, dim)
        attention(self.query)
        if tells:
            self.key, self.value = Own(tells, dim, dim), Own(tells, dim, dim)
            attention(self.key, self.value)
        if writes:
            self.move_key, self.move_value = Own(1, dim, dim), Own(1, dim, dim)
            attention(self.move_key, self.move_value)
        self.up, self.down = Own(works, dim, hidden), Own(works, hidden, dim)
        for one in self.out.each:
            nn.init.zeros_(one.bias)

    def forward(self, x, path=None, known=None):
        """x [tokens, rows, dim]. path [times, rows, dim]: also read. known: keys and values of more that is read, [rows, heads, tokens, size]"""
        z = self.norm1(x if path is None else torch.cat((x, path)))
        told = [heads_of(layer(z), self.heads) for layer in (self.key, self.value)] if hasattr(self, "key") else known
        if known and told is not known:
            told = [torch.cat(both, 2) for both in zip(known, told)]
        heard = F.scaled_dot_product_attention(heads_of(self.query(z[:self.works]), self.heads), *told)
        x = x[:self.works] + self.out(heard.permute(2, 0, 1, 3).flatten(2))
        return x + self.down(F.gelu(self.up(self.norm2(x))))

    def write(self, x, known):
        """x [moves, rows, dim]: a token for each move, all with the same weights. Each reads what is known and the tokens before it."""
        moves, rows, dim = x.shape
        z = self.norm1(x).view(1, -1, dim)
        ask, key, value = (heads_of(layer(z).view(moves, rows, -1), self.heads) for layer in (self.query, self.move_key, self.move_value))
        key, value = (torch.cat(both, 2) for both in zip(known, (key, value)))
        before = torch.ones(moves, key.shape[2], dtype=torch.bool, device=x.device).tril(key.shape[2] - moves - 1)
        heard = F.scaled_dot_product_attention(ask, key, value, before)
        x = x + self.out(heard.permute(2, 0, 1, 3).reshape(1, -1, dim)).view(moves, rows, dim)
        return x + self.down(F.gelu(self.up(self.norm2(x).view(1, -1, dim)))).view(moves, rows, dim)


def network(fitted=0, **kind):
    """The one here with these blocks, as remote/ffn_test.py and remote/faster.py try it, or main.Model of this kind."""
    from main import Model
    return EntityModel(blocks=fitted, **kind) if fitted else Model(sight=True, fine=True, **kind)


class EntityModel(nn.Module):
    def __init__(self, action_space=279, width=256, blocks=4, decoder=0, action=False, thinkers=1, path="cars", moves=1):
        """width: numbers per token. A head of attention has 64 of them.
        blocks: how many. The last one works on the own car alone. Or for each one, how many entities it works on. All are read in each.
                "alone": none, but each entity but the own car passes a feed-forward network of its own once, without having looked at anything.
        decoder: so many blocks come after them, in which one token asks for what the blocks before have left.
        action: that token is a learned one, not the own car's. thinkers: so many tokens ask there, the others learned ones, and also
        each other (Perceiver IO).
        path: who gets the 85 numbers on where the ball will be, "cars": each car by how much it would miss it, the own one also from which
        side, or "ball", or "tokens": five more that are only read.
        moves: so many in a row the decoder can write."""
        super().__init__()
        alone = blocks == "alone"
        works = () if alone else (ENTITIES,) * (blocks - 1) + (1,) if isinstance(blocks, int) else blocks
        if not decoder and (action or thinkers > 1 or works[-1:] != (1,)):
            raise ValueError("The last block has to work on one token alone.")
        if moves > 1 and (not decoder or thinkers > 1):
            raise ValueError("Several moves need a decoder in which one token asks.")
        self.sight, self.heads, self.path, self.moves = Sight(True), width // 64, path, moves
        tokens, times = ENTITIES + len(TIMES) * (path == "tokens"), len(TIMES)
        more = {"cars": (sum(PATH) - times, 0, times, 0, 0), "ball": (0, 0, 0, sum(PATH), 0), "tokens": (0,) * ENTITIES}[path]
        sizes = 26 + FINE[0], 7 + SIZE - sum(PATH), 22 + FINE[1], 9 + FINE[2], 15 * PADS
        self.encoders = nn.ModuleList(MLP(size + extra, width, width) for size, extra in zip(sizes, more))
        if path == "tokens":
            self.path_up, self.path_down = Own(len(TIMES), 17, width), Own(len(TIMES), width, width)
        self.blocks = nn.ModuleList(Block(width, self.heads, 4 * width, some, tokens) for some in works)
        if alone:
            self.alone_norm, self.alone_up, self.alone_down = nn.LayerNorm(width, eps=1e-6), Own(ENTITIES - 1, width, 4 * width), Own(ENTITIES - 1, 4 * width, width)
        if decoder:
            self.norm, self.key, self.value = nn.LayerNorm(width, eps=1e-6), Own(tokens, width, width), Own(tokens, width, width)
            attention(self.key, self.value)
        self.decoder = nn.ModuleList(Block(width, self.heads, 4 * width, thinkers if i < decoder - 1 else 1, thinkers if thinkers > 1 else 0, moves > 1) for i in range(decoder))
        self.action, learned = action, action + thinkers - 1
        if learned:
            self.learned = nn.Parameter(torch.randn(learned, 1, width) / 2)
        if moves > 1:
            from bc_loader import load_action_table
            self.register_buffer("table", torch.as_tensor(load_action_table(), dtype=torch.float32))
            self.said, self.turn = MLP(8, width, width), nn.Parameter(torch.randn(moves - 1, 1, width) / 2)
        self.policy = MLP(width, 2 * width, action_space)

    def scale_to(self, rows):
        """Mean and spread of all it sees, from some training rows [n, 234]."""
        self.sight.scale_to(rows)
        return self

    def forward(self, *objects, said=None):
        """Odds of the move now [rows, moves]. said [rows, n]: the numbers of this move and the next ones. Then the odds of n + 1 moves
        in a row, each knowing those before it [n + 1, rows, moves]."""
        rows, times = torch.cat(objects, -1), len(TIMES)
        own, other, ball, game, _, path, distances, moment, *closer = self.sight(rows).split((26, 22, 9, 7, 170, *PATH, SIZE - sum(PATH), *FINE), 1)
        own, other, ball = (torch.cat(pair, 1) for pair in zip((own, other, ball), closer))
        with torch.no_grad(), torch.autocast(rows.device.type, enabled=False):  # half precision is too coarse for places
            pads = look_at(rows[:, 64:].float())
        if self.path == "tokens":
            path = torch.cat((path.view(-1, 5, times, 3).transpose(1, 2).flatten(2), distances.view(-1, 2, times).mT), 2)
            path = self.path_down(F.gelu(self.path_up(path.transpose(0, 1))))
        elif self.path == "cars":
            own, other, path = torch.cat((own, path, distances[:, :times]), 1), torch.cat((other, distances[:, times:]), 1), None
        else:
            ball, path = torch.cat((ball, path, distances), 1), None
        entities = own, torch.cat((game, moment), 1), other, ball, pads
        x = torch.stack([encoder(entity) for encoder, entity in zip(self.encoders, entities)])
        for block in self.blocks:
            worked = block(x, path)
            x = worked if block.works == ENTITIES else torch.cat((worked, x[block.works:]))
        if hasattr(self, "alone_up"):
            x = torch.cat((x[:1], x[1:] + self.alone_down(F.gelu(self.alone_up(self.alone_norm(x[1:]))))))
        if len(self.decoder):
            z = self.norm(x if path is None else torch.cat((x, path)))
            known = [heads_of(layer(z), self.heads) for layer in (self.key, self.value)]
            x = x[:1]
            if hasattr(self, "learned"):
                learned = self.learned.expand(-1, len(rows), -1)
                x = learned if self.action else torch.cat((x, learned))
            if said is not None:
                x = torch.cat((x, x + self.turn[:said.shape[1]] + self.said(self.table[said.T])))
            for block in self.decoder:
                x = block(x, known=known) if said is None else block.write(x, known)
        return self.policy(x[0] if said is None else x)


def like(weights):
    """An untrained network of the kind that these weights belong to."""
    def many(start):
        return sum(name.startswith(start) and name.endswith(".weight") for name in weights)
    works = []
    while some := many(f"blocks.{len(works)}.query."):
        works.append(some)
    decoder, thinkers = sum(name.startswith("decoder.") and name.endswith(".norm1.weight") for name in weights), many("decoder.0.key.") or 1
    return EntityModel(len(weights["policy.fc2.weight"]), len(weights["encoders.0.fc2.weight"]), "alone" if "alone_norm.weight" in weights else tuple(works), decoder,
                       len(weights.get("learned", ())) == thinkers, thinkers,
                       "tokens" if "path_up.each.0.weight" in weights else "ball" if weights["encoders.3.fc1.weight"].shape[1] > 9 + FINE[2] else "cars",
                       len(weights.get("turn", ())) + 1)
