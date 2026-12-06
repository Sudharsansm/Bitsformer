"""Non-causal local-window attention."""
from __future__ import annotations

import torch
import torch.nn as nn

from .functional import apply_rope, sdpa
from ..core.layers import FeedForward, RMSNorm


class WindowBlock(nn.Module):
    """Non-causal attention to bytes within ``radius`` on both sides."""

    def __init__(self, dim, heads, radius, theta=10000.0, dropout=0.0):
        super().__init__()
        self.heads, self.radius, self.theta = heads, radius, theta
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.ffn = FeedForward(dim, max(32, 32 * round(dim * 8 / 3 / 32)), dropout)

    def forward(self, x, real):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        pos = torch.arange(T, device=x.device)
        q, k = apply_rope(q, pos, self.theta), apply_rope(k, pos, self.theta)
        block = max(self.radius, 32)
        out = []
        for s in range(0, T, block):                       # linear in T
            e = min(s + block, T)
            lo, hi = max(0, s - self.radius), min(T, e + self.radius)
            dist = (pos[s:e, None] - pos[None, lo:hi]).abs()
            near = (dist <= self.radius)[None, None]
            mask = near & (real[:, None, None, lo:hi] | (dist == 0)[None, None])
            out.append(sdpa(q[:, :, s:e], k[:, :, lo:hi], v[:, :, lo:hi], mask=mask))
        x = x + self.out(torch.cat(out, 2).transpose(1, 2).reshape(B, T, D))
        return x + self.ffn(self.norm2(x))
