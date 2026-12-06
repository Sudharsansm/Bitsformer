"""The global latent model: the stack every model family reuses (3.4)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ..attention.global_attention import GlobalAttention
from ..attention.modules import CrossAttention
from .layers import FeedForward, RMSNorm
from .moe import MoEFeedForward


class GlobalLayer(nn.Module):
    """x + Attn(RMSNorm(x)); x + FFN(RMSNorm(x)); optional cross-attention to source latents."""

    def __init__(self, config, is_global: bool, causal: bool = True, cross: bool = False):
        super().__init__()
        d = config.hidden_size
        self.is_global = is_global
        self.norm1 = RMSNorm(d)
        self.attn = GlobalAttention(config, is_global, causal)
        self.norm2 = RMSNorm(d)
        if getattr(config, "num_experts", 0) > 1:
            self.ffn = MoEFeedForward(d, config.ffn_hidden_size, config.num_experts,
                                      config.experts_per_token, config.moe_aux_weight, config.dropout)
        else:
            self.ffn = FeedForward(d, config.ffn_hidden_size, config.dropout)
        self.cross_norm = RMSNorm(d) if cross else None
        self.cross = CrossAttention(d, d, config.num_attention_heads) if cross else None
        self.checkpoint = False

    def forward(self, x, start=0, cache=None, padding=None, source=None, source_mask=None):
        def run(x):
            x = x + self.attn(self.norm1(x), start, cache, padding)
            if self.cross is not None and source is not None:
                mask = None if source_mask is None else source_mask[:, None, :].expand(-1, x.shape[1], -1)
                x = x + self.cross(self.cross_norm(x), source, mask=mask)
            return x + self.ffn(self.norm2(x))

        if self.checkpoint and self.training and cache is None and torch.is_grad_enabled():
            return checkpoint(run, x, use_reentrant=False)
        return run(x)


class GlobalStack(nn.Module):
    def __init__(self, config, num_layers=None, causal=True, cross=False, all_global=False):
        super().__init__()
        n = num_layers or config.num_hidden_layers
        flags = [all_global or config.is_global_layer(i, n) for i in range(n)]
        self.layers = nn.ModuleList(GlobalLayer(config, g, causal, cross and g) for g in flags)
        self.norm = RMSNorm(config.hidden_size)

    def forward(self, x, start=0, caches=None, padding=None, source=None, source_mask=None):
        for i, layer in enumerate(self.layers):
            x = layer(x, start, None if caches is None else caches[i], padding, source, source_mask)
        return self.norm(x)
