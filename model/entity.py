"""The entity transformer fitted to the game. main.Model treats all of its five tokens alike, as a language model treats words.
Here everything knows what it is:

- Each entity has its own queries, keys, values and feed-forward network.
- Where the ball will be in 0.25 to 2 seconds (model/sight.py) belongs to the cars, not to the game: each knows by how much it would miss it.
- The token of the pads knows how to get to each of them. No pad is a token of its own.
- The last block works on the own car alone, and the move is read off its token. Nobody would look at the others after it.

It can also be split into an encoder and a decoder. The encoder's blocks work on all entities. The decoder's then work on one token
only, the own car's or a learned one, which asks for what it needs to pick the move (cross-attention). Keys and values of all that it
reads are worked out once, for all blocks of the decoder, and not in each block as in other transformers (own_keys=True does that). So a
block of it has a sixth of the sums of one of the encoder, and takes a third of its time on an RTX 3060.

Such a decoder can also write several moves in a row (moves=4), one for each decision, as a language model writes words: each token knows
the moves before it. In play the first is all that's needed, and costs the same as without the others.

It sees what main.Model(sight=True, fine=True) sees, and what main.Model(..., fitted_inputs=True) sees in the very same tokens. It's trained and
played in the same way.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.modules import MLP
from model.sight import TIMES, Sight, sizes_for

ENTITIES = 5  # own car, game, other car, ball and pads, in this order


class Own(nn.Module):
    """A linear layer of its own for each of n tokens."""

    def __init__(self, n, size, out):
        super().__init__()
        self.each = nn.ModuleList(nn.Linear(size, out) for _ in range(n))

    def forward(self, x):
        """x [n, rows, size]"""
        return torch.baddbmm(torch.stack([one.bias for one in self.each])[:, None], x, torch.stack([one.weight for one in self.each]).mT)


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
    def __init__(self, action_space=279, width=256, blocks=4, decoder=0, action=False, thinkers=1, path="cars", moves=1, own_keys=False):
        """width: numbers per token. A head of attention has 64 of them.
        blocks: how many. The last one works on the own car alone. Or for each one, how many entities it works on. All are read in each.
        decoder: so many blocks come after them, in which one token asks for what the blocks before have left.
        action: that token is a learned one, not the own car's. thinkers: so many tokens ask there, the others learned ones, and also
        each other (Perceiver IO).
        path: who gets the 85 numbers on where the ball will be (Sight.for_tokens), "cars" or "ball", or "tokens": five more that are only read.
        moves: so many in a row the decoder can write.
        own_keys: each block of the decoder works out keys and values of its own from what the encoder has left. Without it they share one set."""
        super().__init__()
        works = (ENTITIES,) * (blocks - 1) + (1,) if isinstance(blocks, int) else blocks
        if not decoder and (action or thinkers > 1 or works[-1:] != (1,)):
            raise ValueError("The last block has to work on one token alone.")
        if moves > 1 and (not decoder or thinkers > 1):
            raise ValueError("Several moves need a decoder in which one token asks.")
        self.sight, self.heads, self.path, self.moves = Sight(True), width // 64, path, moves
        tokens = ENTITIES + len(TIMES) * (path == "tokens")
        own, other, ball, game, pads = sizes_for(path)
        self.encoders = nn.ModuleList(MLP(size, width, width) for size in (own, game, other, ball, pads))
        if path == "tokens":
            self.path_up, self.path_down = Own(len(TIMES), 17, width), Own(len(TIMES), width, width)
        self.blocks = nn.ModuleList(Block(width, self.heads, 4 * width, some, tokens) for some in works)
        if decoder:
            self.norm, self.key, self.value = nn.LayerNorm(width, eps=1e-6), Own(tokens, width, width), Own(tokens, width, width)
            attention(self.key, self.value)
            if own_keys:  # for the blocks after the first
                self.keys, self.values = (nn.ModuleList(Own(tokens, width, width) for _ in range(decoder - 1)) for _ in range(2))
                attention(*self.keys, *self.values)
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
        (own, other, ball, game, pads), path = self.sight.for_tokens(rows, self.path)
        if path:
            path = torch.cat((path[0].view(-1, 5, times, 3).transpose(1, 2).flatten(2), path[1].view(-1, 2, times).mT), 2)
            path = self.path_down(F.gelu(self.path_up(path.transpose(0, 1))))
        x = torch.stack([encoder(entity) for encoder, entity in zip(self.encoders, (own, game, other, ball, pads))])
        for block in self.blocks:
            worked = block(x, path)
            x = worked if block.works == ENTITIES else torch.cat((worked, x[block.works:]))
        if len(self.decoder):
            z = self.norm(x if path is None else torch.cat((x, path)))
            sets = [(self.key, self.value), *(zip(self.keys, self.values) if hasattr(self, "keys") else ())]
            known = [[heads_of(layer(z), self.heads) for layer in both] for both in sets]
            x = x[:1]
            if hasattr(self, "learned"):
                learned = self.learned.expand(-1, len(rows), -1)
                x = learned if self.action else torch.cat((x, learned))
            if said is not None:
                x = torch.cat((x, x + self.turn[:said.shape[1]] + self.said(self.table[said.T])))
            for i, block in enumerate(self.decoder):
                read = known[i % len(known)]
                x = block(x, known=read) if said is None else block.write(x, read)
        return self.policy(x[0] if said is None else x)


def like(weights):
    """An untrained network of the kind that these weights belong to."""
    def many(start):
        return sum(name.startswith(start) and name.endswith(".weight") for name in weights)
    works = []
    while some := many(f"blocks.{len(works)}.query."):
        works.append(some)
    decoder, thinkers = sum(name.startswith("decoder.") and name.endswith(".norm1.weight") for name in weights), many("decoder.0.key.") or 1
    return EntityModel(len(weights["policy.fc2.weight"]), len(weights["encoders.0.fc2.weight"]), tuple(works), decoder,
                       len(weights.get("learned", ())) == thinkers, thinkers,
                       "tokens" if "path_up.each.0.weight" in weights else "ball" if weights["encoders.3.fc1.weight"].shape[1] == sizes_for("ball")[2] else "cars",
                       len(weights.get("turn", ())) + 1, any(name.startswith("keys.") for name in weights))
