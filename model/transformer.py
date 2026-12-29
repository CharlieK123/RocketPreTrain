import torch
import torch.nn as nn
from .modules import Block, MultiHeadAttPool, MLP


class Transformer(nn.Module):
    def __init__(self, dim, num_blocks, att_heads, ffn_hidden, pool_heads, policy_hidden, action_space, drop=0.0, ffn="shared", attention="shared"):
        super().__init__()

        first = int(ffn[5:]) if ffn.startswith("first") else 0  # so many blocks have one network for both cars and the ball, the others own ones
        self.blocks = nn.ModuleList([
            Block(dim, att_heads, ffn_hidden, drop, "together" if i < first else "own" if first else ffn, attention) for i in range(num_blocks)
        ])

        self.att_pool = MultiHeadAttPool(dim, pool_heads)
        self.policy = MLP(dim, policy_hidden, action_space)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)

        x = self.att_pool(x)
        x = self.policy(x)
        return x
