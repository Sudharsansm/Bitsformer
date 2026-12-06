"""Bytes of a patch -> latent (3.3)."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..attention.modules import CrossAttention
from ..core.config import BitsformerConfig
from ..core.layers import LocalBlock, RMSNorm


class LocalEncoder(nn.Module):
    """Causal attention inside a patch (plus a short left context), then query pooling (Eq. 3)."""

    def __init__(self, config: BitsformerConfig):
        super().__init__()
        c = config
        self.left, self.m = c.encoder_left_context, c.latents_per_patch
        self.embed = nn.Embedding(c.vocab_size, c.local_hidden_size)
        self.ngram = nn.Embedding(c.ngram_buckets, c.local_hidden_size) if c.ngram_buckets else None
        self.blocks = nn.ModuleList(
            LocalBlock(c.local_hidden_size, c.local_num_heads, c.encoder_band, c.rope_theta, c.dropout)
            for _ in range(c.local_encoder_layers))
        self.norm = RMSNorm(c.local_hidden_size)
        self.queries = nn.Parameter(torch.randn(self.m, c.hidden_size) * c.initializer_range)
        self.pool = CrossAttention(c.hidden_size, c.local_hidden_size, c.local_num_heads)
        self.length_embed = nn.Embedding(c.longest_patch + 1, c.hidden_size)

    def embed_bytes(self, ids, prev):
        """prev: (B, 2) the two bytes before ids (PAD at the start)."""
        x = self.embed(ids)
        if self.ngram is not None:
            full = torch.cat([prev, ids], 1)
            a, b, c = full[:, :-2], full[:, 1:-1], full[:, 2:]
            buckets = self.ngram.num_embeddings
            x = x + self.ngram((b * 263 + c) % buckets) + self.ngram((a * 69169 + b * 263 + c + 1) % buckets)
        return x

    def encode(self, ids, prev, patch_start_abs, start, caches):
        x = self.embed_bytes(ids, prev)
        lowest = (patch_start_abs - self.left).clamp_min(0)
        new = []
        for i, block in enumerate(self.blocks):
            x, c = block(x, start, None if caches is None else caches[i], lowest)
            new.append(c)
        return self.norm(x), (None if caches is None else new)

    def pool_patches(self, h, starts, lengths):
        """h: (n, d_loc) one sequence; starts/lengths: (P,) rows of h. Returns (P, m, d)."""
        P, L = starts.shape[0], int(lengths.max())
        offsets = torch.arange(L, device=h.device)
        index = (starts[:, None] + offsets[None]).clamp_max(h.shape[0] - 1)
        mask = offsets[None] < lengths[:, None]
        group = h[index]                                              # (P, L, d_loc)
        q = self.queries[None].expand(P, -1, -1)
        z = self.pool(q, group, mask=mask[:, None, :].expand(-1, self.m, -1))
        return z + self.length_embed(lengths.clamp_max(self.length_embed.num_embeddings - 1))[:, None]
