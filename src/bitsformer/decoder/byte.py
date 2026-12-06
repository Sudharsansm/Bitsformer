"""Latent -> bytes (3.5)."""
from __future__ import annotations

import torch.nn as nn

from ..attention.modules import CrossAttention
from ..core.config import BitsformerConfig
from ..core.layers import LocalBlock, RMSNorm


class LocalDecoder(nn.Module):
    """Byte-level causal attention conditioned on global outputs by cross-attention (3.5)."""

    def __init__(self, config: BitsformerConfig):
        super().__init__()
        c = config
        self.m = c.latents_per_patch
        self.embed = nn.Embedding(c.vocab_size, c.local_hidden_size)
        self.blocks = nn.ModuleList(
            LocalBlock(c.local_hidden_size, c.local_num_heads, c.decoder_window, c.rope_theta, c.dropout)
            for _ in range(c.local_decoder_layers))
        self.cross_norm = RMSNorm(c.local_hidden_size)
        self.cross = CrossAttention(c.local_hidden_size, c.hidden_size, c.local_num_heads)
        self.norm = RMSNorm(c.local_hidden_size)

    def forward(self, ids, cond, start, caches):
        """cond: (B, T, m, d) global outputs of the patch each byte is conditioned on."""
        B, T = ids.shape
        x = self.embed(ids)
        # each byte attends to its own m latents
        y = self.cross(self.cross_norm(x).reshape(B * T, 1, -1), cond.reshape(B * T, self.m, -1))
        x = x + y.reshape(B, T, -1)
        new = []
        for i, block in enumerate(self.blocks):
            x, c = block(x, start, None if caches is None else caches[i])
            new.append(c)
        return self.norm(x), (None if caches is None else new)
