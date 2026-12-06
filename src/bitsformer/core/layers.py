"""RMSNorm, gated feed-forward and the byte-level block."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..attention.modules import SimpleAttention


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.type_as(x) * self.weight


class FeedForward(nn.Module):
    """Gated SiLU (SwiGLU)."""

    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


class LocalBlock(nn.Module):
    def __init__(self, dim, heads, band, theta=10000.0, dropout=0.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = SimpleAttention(dim, heads, band, theta, dropout)
        self.norm2 = RMSNorm(dim)
        self.ffn = FeedForward(dim, max(32, 32 * round(dim * 8 / 3 / 32)), dropout)

    def forward(self, x, start, cache=None, lowest_abs=None):
        a, cache = self.attn(self.norm1(x), start, cache, lowest_abs)
        x = x + a
        return x + self.ffn(self.norm2(x)), cache
