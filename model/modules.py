import torch
import torch.nn as nn

from model.sight import FINE, SIZE, Sight


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, drop=0.0):
        super().__init__()

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.act1 = nn.GELU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act1(self.fc1(x)))))


class Block(nn.Module):
    def __init__(self, dim, att_heads, ffn_hidden, drop=0.0):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.att = nn.MultiheadAttention(dim, att_heads, dropout=drop, batch_first=True, bias=True)

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.fwd = MLP(dim, ffn_hidden, dim, drop=drop)

    def forward(self, x):
        z = self.norm1(x)
        x = x + self.att(z, z, z, need_weights=False)[0]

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
    def __init__(self, dim, hidden_size, sight=False, fine=False):
        """sight: every input comes with mean 0 and spread 1, and the fourth token, whose own seven inputs are mostly
        clock and score, also gets what model/sight.py works out.
        fine: with sight, both cars and the ball bring their places and speeds once more, magnified."""
        super().__init__()

        self.sight = Sight(fine) if sight else None
        own, other, ball = FINE if sight and fine else (0, 0, 0)

        self.self_encoder = MLP(26 + own, hidden_size, dim)
        self.opp_encoder = MLP(22 + other, hidden_size, dim)
        self.ball_encoder = MLP(9 + ball, hidden_size, dim)
        self.env_encoder = MLP(7 + (SIZE if sight else 0), hidden_size, dim)
        self.boost_encoder = MLP(170, hidden_size, dim)

    def forward(self, self_vec, opp_vec, ball_vec, env_vec, boost_vec):
        if self.sight:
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
