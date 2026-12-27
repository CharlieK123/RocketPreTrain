import torch
import torch.nn as nn
from .modules import Block, MultiHeadAttPool, MLP


class Transformer(nn.Module):
    def __init__(self, dim, num_blocks, att_heads, ffn_hidden, pool_heads, policy_hidden, action_space, drop=0.0, ffn="shared"):
        super().__init__()

        self.blocks = nn.ModuleList([
            Block(dim, att_heads, ffn_hidden, drop, ffn) for _ in range(num_blocks)
        ])

        self.att_pool = MultiHeadAttPool(dim, pool_heads)
        self.policy = MLP(dim, policy_hidden, action_space)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)

        x = self.att_pool(x)
        x = self.policy(x)
        return x
