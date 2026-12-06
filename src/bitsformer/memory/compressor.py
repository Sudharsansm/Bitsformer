"""Tier 2 summaries."""
from __future__ import annotations

import torch.nn as nn


class Compressor(nn.Module):
    """Tier 2: one learned summary key-value pair per chunk of older entries (paper 3.6)."""

    def __init__(self, head_dim: int):
        super().__init__()
        self.score = nn.Linear(head_dim, 1, bias=False)
        self.k_proj = nn.Linear(head_dim, head_dim, bias=False)
        self.v_proj = nn.Linear(head_dim, head_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.score.weight)           # starts as mean pooling
        nn.init.eye_(self.k_proj.weight)
        nn.init.eye_(self.v_proj.weight)

    def forward(self, k, v):
        """k, v: (B, heads, chunks, entries_per_chunk, dim) -> (B, heads, chunks, dim)."""
        w = self.score(k).squeeze(-1).softmax(-1)[..., None]
        return self.k_proj((w * k).sum(-2)), self.v_proj((w * v).sum(-2))
