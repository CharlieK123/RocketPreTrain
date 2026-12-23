import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, drop=0.0):
        super().__init__()

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.act1 = nn.GELU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.drop = nn.Dropout()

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
        x = x + self.att(self.norm1(x))
        x = x + self.fwd(self.norm2(x))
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

        att_scores = self.scores(x).softmax(dim=-1)

        att_val = self.values(x).reshape(B, N, self.pool_heads, self.head_dim)

        x = torch.einsum("bnh,bnhd->bhd", att_scores, att_val)

        return x.reshape(B, D)


