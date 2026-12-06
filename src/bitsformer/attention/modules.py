"""Windowed byte self-attention and cross-attention."""
from __future__ import annotations

import torch
import torch.nn as nn

from .functional import apply_rope, banded_attention, sdpa


class SimpleAttention(nn.Module):
    """Banded causal self-attention for byte-level modules, with a rolling cache."""

    def __init__(self, dim: int, heads: int, band: int, theta: float = 10000.0, dropout: float = 0.0):
        super().__init__()
        self.heads, self.band, self.theta, self.dropout = heads, band, theta, dropout
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, start: int, cache=None, lowest_abs=None):
        """start: absolute position of x[:, 0]. cache: dict {k, v} of earlier positions or None.
        lowest_abs: (B, T) absolute lowest visible position per query."""
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        pos = torch.arange(start, start + T, device=x.device)
        q = apply_rope(q, pos, self.theta)
        k = apply_rope(k, pos, self.theta)
        past = 0
        if cache is not None and "k" in cache:
            past = cache["k"].shape[2]
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        base = start - past
        low = None if lowest_abs is None else lowest_abs - base
        y = banded_attention(q, k, v, self.band, past, lowest=low,
                             dropout=self.dropout if self.training else 0.0)
        new_cache = None
        if cache is not None:
            keep = min(k.shape[2], max(self.band - 1, 0))
            new_cache = {"k": k[:, :, k.shape[2] - keep:], "v": v[:, :, v.shape[2] - keep:]}
        return self.out(y.transpose(1, 2).reshape(B, T, D)), new_cache


class CrossAttention(nn.Module):
    """Queries from x, keys/values from a context of another width."""

    def __init__(self, dim: int, context_dim: int, heads: int, inner_dim: int | None = None):
        super().__init__()
        inner = inner_dim or dim
        self.heads = heads
        self.q = nn.Linear(dim, inner, bias=False)
        self.k = nn.Linear(context_dim, inner, bias=False)
        self.v = nn.Linear(context_dim, inner, bias=False)
        self.out = nn.Linear(inner, dim, bias=False)

    def split(self, x):
        B, T, D = x.shape
        return x.view(B, T, self.heads, D // self.heads).transpose(1, 2)

    def forward(self, x, context=None, mask=None, kv=None):
        """mask: (B, Tq, Tk) bool. kv: precomputed (k, v) to reuse a source encoding."""
        q = self.split(self.q(x))
        k, v = kv if kv is not None else (self.split(self.k(context)), self.split(self.v(context)))
        y = sdpa(q, k, v, mask=None if mask is None else mask[:, None])
        return self.out(y.transpose(1, 2).flatten(2))
