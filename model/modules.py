import torch
import torch.nn as nn
import torch.nn.functional as F

from model.sight import FINE, SIZE, Sight, sizes_for


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, drop=0.0):
        super().__init__()

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.act1 = nn.GELU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act1(self.fc1(x)))))


class EntityFFN(nn.Module):
    """A feed-forward network of its own for each of the five entities: own car, other car, ball, game and pads.

    common: so many of the hidden units belong to both cars and the ball together, which obey the same physics. It's the
    same as a small shared network next to their own ones, and the number of sums per row stays that of one network for all.
    whose: the number of the network that each entity passes, if some have one together.
    """

    def __init__(self, dim, hidden, common=0, entities=5, bodies=3, whose=()):
        super().__init__()

        def layers():
            return nn.Linear(dim, hidden), nn.Linear(hidden, dim)

        def cut(up, down, units):
            """Only these hidden units of two layers that were drawn for all of them, so every weight starts as large as in an MLP."""
            up.weight, up.bias, down.weight = (nn.Parameter(w.detach()[units].clone()) for w in (up.weight, up.bias, down.weight.mT))
            down.weight = nn.Parameter(down.weight.detach().mT.contiguous())
            return up, down

        self.bodies = bodies if common else 0
        self.whose = whose or range(entities)
        own = [cut(*layers(), slice(common if i < self.bodies else 0, None)) for i in range(max(self.whose) + 1)]
        self.up, self.down = (nn.ModuleList(some) for some in zip(*own))
        if common:
            self.common_up, self.common_down = cut(*layers(), slice(common))
            self.common_down.bias = None

    def forward(self, x):
        """x [rows, entities, dim]. All entities go through together, as one batch of matrices."""
        up, bias, down = ([getattr(some[i], name) for i in self.whose] for some, name in ((self.up, "weight"), (self.up, "bias"), (self.down, "weight")))
        for i in range(self.bodies):
            up[i], bias[i] = torch.cat((self.common_up.weight, up[i])), torch.cat((self.common_up.bias, bias[i]))
            down[i] = torch.cat((self.common_down.weight, down[i]), 1)
        x = torch.baddbmm(torch.stack(bias)[:, None], x.transpose(0, 1), torch.stack(up).mT)
        x = torch.baddbmm(torch.stack([self.down[i].bias for i in self.whose])[:, None], F.gelu(x), torch.stack(down).mT)
        return x.transpose(0, 1)


class CorrectedFFN(MLP):
    """One feed-forward network for all five entities, and for each of them a correction of its own to both weight matrices.

    A correction has a low rank, so it's a small change with few weights. It starts at nothing, so all start as an MLP.
    """

    def __init__(self, dim, hidden, rank, entities=5):
        super().__init__(dim, hidden, dim)

        def corrections(width_in, width_out):
            into, out = (nn.ModuleList(nn.Linear(*size, bias=False) for _ in range(entities)) for size in ((width_in, rank), (rank, width_out)))
            for layer in out:
                nn.init.zeros_(layer.weight)
            return nn.ModuleList((into, out))

        self.up, self.down = corrections(dim, hidden), corrections(hidden, dim)

    @staticmethod
    def correction(layers, x):
        x = x.transpose(0, 1)
        for some in layers:
            x = torch.bmm(x, torch.stack([layer.weight for layer in some]).mT)
        return x.transpose(0, 1)

    def forward(self, x):
        x = self.act1(self.fc1(x) + self.correction(self.up, x))
        return self.fc2(x) + self.correction(self.down, x)


class SplitFFN(nn.Module):
    """Both cars and the ball get the sum of two networks: a full one that all three share, for the physics that they have in
    common, and one of their own, half as wide, for what is different about them. Game and pads have a full one each.

    Nothing about that sum says what belongs where. So the own ones start at nothing, and in training their size costs
    something (PULL): whatever helps all three is cheaper in the shared one. size: for each of the three the mean square of what
    its own one adds, as a share of that of the shared one.
    """

    def __init__(self, dim, hidden, bodies=3, others=2):
        super().__init__()
        self.shared = MLP(dim, hidden, dim)
        self.own = EntityFFN(dim, hidden // 2, entities=bodies)
        self.others = EntityFFN(dim, hidden, entities=others)
        for layer in self.own.down:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        bodies, others = x.split([len(self.own.up), len(self.others.up)], 1)
        shared, own = self.shared(bodies), self.own(bodies)
        if self.training:
            self.size = own.float().square().mean((0, 2)) / shared.detach().float().square().mean((0, 2))
        return torch.cat((shared + own, self.others(others)), 1)


def ffn_of(kind, dim, hidden, drop=0.0):
    """shared: one network for all entities. own: one for each. bodies: the same, but cars and ball share a quarter of theirs.
    corrected: one for all, and for each entity a correction with an eighth of the full rank.
    bodies_first: one for each, and Block has one more in front of them.
    together: one for both cars and the ball, one for game, one for pads.
    split: one for each, those of cars and ball as a part that they share plus a smaller one of their own (SplitFFN)."""
    if kind == "shared":
        return MLP(dim, hidden, dim, drop=drop)
    if kind == "corrected":
        return CorrectedFFN(dim, hidden, dim // 8)
    if kind == "together":
        return EntityFFN(dim, hidden, whose=(0, 0, 0, 1, 2))
    if kind == "split":
        return SplitFFN(dim, hidden)
    return EntityFFN(dim, hidden, {"own": 0, "bodies_first": 0, "bodies": hidden // 4}[kind])


class EntityAttention(nn.Module):
    """Attention in which each of the five entities has queries, keys, values and an output of its own. With the same weights for
    all it's nn.MultiheadAttention."""

    def __init__(self, dim, heads, entities=5):
        super().__init__()
        self.heads = heads
        self.look = nn.ModuleList(nn.Linear(dim, 3 * dim) for _ in range(entities))  # query, key and value
        self.out = nn.ModuleList(nn.Linear(dim, dim) for _ in range(entities))
        for layer in self.look:
            nn.init.xavier_uniform_(layer.weight)
        for layer in (*self.look, *self.out):
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        """x [rows, entities, dim]"""
        def own(layers, x):
            return torch.baddbmm(torch.stack([one.bias for one in layers])[:, None], x, torch.stack([one.weight for one in layers]).mT)

        rows, entities, dim = x.shape
        seen = own(self.look, x.transpose(0, 1)).view(entities, rows, 3, self.heads, -1)
        heard = F.scaled_dot_product_attention(*seen.permute(2, 1, 3, 0, 4))  # each [rows, heads, entities, dim / heads]
        return own(self.out, heard.permute(2, 0, 1, 3).reshape(entities, rows, dim)).transpose(0, 1)


class Block(nn.Module):
    def __init__(self, dim, att_heads, ffn_hidden, drop=0.0, ffn="shared", attention="shared"):
        """attention: shared, or own for weights of its own for each entity (EntityAttention).
        ffn: ffn_of. With bodies_first both cars and the ball pass one small network, the same for all three, and what comes
        out goes through each one's own. Game and pads pass only their own."""
        super().__init__()

        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.att = EntityAttention(dim, att_heads) if attention == "own" else nn.MultiheadAttention(dim, att_heads, dropout=drop, batch_first=True, bias=True)

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.fwd = ffn_of(ffn, dim, ffn_hidden, drop)
        self.first = nn.Sequential(nn.LayerNorm(dim, eps=1e-6), MLP(dim, ffn_hidden // 4, dim, drop=drop)) if ffn == "bodies_first" else None

    def forward(self, x):
        z = self.norm1(x)
        x = x + (self.att(z) if isinstance(self.att, EntityAttention) else self.att(z, z, z, need_weights=False)[0])

        if self.first:
            bodies, rest = x[:, :3], x[:, 3:]
            x = torch.cat((bodies + self.first(bodies), rest), 1)

        z = self.norm2(x)
        x = x + self.fwd(z)
        return x


class MultiHeadAttPool(nn.Module):
    def __init__(self, dim, pool_heads):
        super().__init__()

        self.pool_heads = pool_heads
        self.head_dim = dim // pool_heads

        self.scores = nn.Linear(dim, pool_heads)
        self.values = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape

        att_scores = self.scores(x).softmax(dim=1)

        att_val = self.values(x).reshape(B, N, self.pool_heads, self.head_dim)

        x = torch.einsum("bnh,bnhd->bhd", att_scores, att_val)

        return x.reshape(B, D)


class EntityEncoder(nn.Module):
    def __init__(self, dim, hidden_size, sight=False, fine=False, fitted=False):
        """sight: every input comes with mean 0 and spread 1, and the fourth token, whose own seven inputs are mostly
        clock and score, also gets what model/sight.py works out.
        fine: with sight, both cars and the ball bring their places and speeds once more, magnified.
        fitted: with both, the tokens get exactly what those of model/entity.py get (Sight.for_tokens): the ball's path goes to the cars, not to
        the fourth token, and the pads bring 15 numbers for each pad, not 5."""
        super().__init__()
        if fitted and not (sight and fine):
            raise ValueError("The inputs of model/entity.py need sight and fine.")

        self.sight = Sight(fine) if sight else None
        self.fitted = fitted
        more = FINE if sight and fine else (0, 0, 0)
        own, other, ball, game, pads = sizes_for() if fitted else (26 + more[0], 22 + more[1], 9 + more[2], 7 + (SIZE if sight else 0), 170)

        self.self_encoder = MLP(own, hidden_size, dim)
        self.opp_encoder = MLP(other, hidden_size, dim)
        self.ball_encoder = MLP(ball, hidden_size, dim)
        self.env_encoder = MLP(game, hidden_size, dim)
        self.boost_encoder = MLP(pads, hidden_size, dim)

    def forward(self, self_vec, opp_vec, ball_vec, env_vec, boost_vec):
        if self.fitted:
            (self_vec, opp_vec, ball_vec, env_vec, boost_vec), _ = self.sight.for_tokens(torch.cat((self_vec, opp_vec, ball_vec, env_vec, boost_vec), -1))
        elif self.sight:
            x = self.sight(torch.cat((self_vec, opp_vec, ball_vec, env_vec, boost_vec), -1))
            self_vec, opp_vec, ball_vec, env_vec, boost_vec, more, *closer = x.split((26, 22, 9, 7, 170, SIZE, *(FINE if self.sight.fine else ())), -1)
            env_vec = torch.cat((env_vec, more), -1)
            if closer:
                self_vec, opp_vec, ball_vec = (torch.cat(pair, -1) for pair in zip((self_vec, opp_vec, ball_vec), closer))

        x = torch.stack((
            self.self_encoder(self_vec),
            self.opp_encoder(opp_vec),
            self.ball_encoder(ball_vec),
            self.env_encoder(env_vec),
            self.boost_encoder(boost_vec),
        ), dim=1)

        return x
