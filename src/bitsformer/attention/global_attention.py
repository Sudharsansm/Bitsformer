"""Local and global layers of the core; MHA, GQA and MLA."""
from __future__ import annotations

import torch
import torch.nn as nn

from .functional import apply_rope, banded_attention, repeat_kv, sdpa
from ..memory.compressor import Compressor
from ..memory.tiered import TieredMemoryMixin


class GlobalAttention(TieredMemoryMixin, nn.Module):
    """One layer. ``mode`` is 'local' (window of w patches), 'global', or 'source' (non-causal)."""

    def __init__(self, config, is_global: bool, causal: bool = True):
        super().__init__()
        c = config
        self.is_global, self.causal = is_global, causal
        self.heads, self.kv_heads, self.head_dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.theta, self.scaling = c.rope_theta, c.rope_scaling
        self.window = getattr(c, "attention_window", None)
        self.m = getattr(c, "latents_per_patch", 1)
        self.mla = c.kv_mode == "mla"
        self.dropout = c.dropout
        d = c.hidden_size
        self.q_proj = nn.Linear(d, self.heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        if self.mla:
            self.d_c, self.d_r = c.mla_latent_dim, c.mla_rope_dim
            self.kv_down = nn.Linear(d, self.d_c, bias=False)
            self.k_up = nn.Linear(self.d_c, self.heads * self.head_dim, bias=False)
            self.v_up = nn.Linear(self.d_c, self.heads * self.head_dim, bias=False)
            self.q_pos = nn.Linear(d, self.heads * self.d_r, bias=False)
            self.k_pos = nn.Linear(d, self.d_r, bias=False)
        else:
            self.k_proj = nn.Linear(d, self.kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(d, self.kv_heads * self.head_dim, bias=False)
        tiered = getattr(c, "memory_mode", "none") == "tiered" and is_global and causal
        self.compressor = Compressor(self.head_dim) if tiered else None
        if tiered:
            self.recent, self.chunk, self.top_k = c.memory_recent_patches, c.memory_chunk_size, c.memory_top_k
        self.retrieval_loss = None
        self.measure_retrieval = False

    def _split(self, x, heads):
        B, T, _ = x.shape
        return x.view(B, T, heads, -1).transpose(1, 2)

    def forward(self, x, start: int = 0, cache=None, padding=None):
        """x: (B, T, d). start: index of x[:, 0] in the global sequence. cache: LayerCache or None.
        padding: (B, T) True for real entries (source encoder only)."""
        B, T, _ = x.shape
        pos = torch.arange(start, start + T, device=x.device)
        q = self._split(self.q_proj(x), self.heads)
        if self.mla:
            y = self._mla(x, q, pos, start, cache, padding)
        else:
            q = apply_rope(q, pos, self.theta, self.scaling)
            k = apply_rope(self._split(self.k_proj(x), self.kv_heads), pos, self.theta, self.scaling)
            v = self._split(self.v_proj(x), self.kv_heads)
            if self.compressor is not None:
                y = self._tiered(q, k, v, start, cache)
            else:
                if cache is not None:
                    cache.k.append(k)
                    cache.v.append(v)
                    k, v = cache.k.get(), cache.v.get()
                y = self._attend(q, k, v, start, cache, padding)
                if cache is not None:
                    self._trim(cache, T)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))

    def _mla(self, x, q, pos, start, cache, padding):
        T = x.shape[1]
        latent = self.kv_down(x)[:, None]                                        # (B,1,T,d_c)
        rpos = apply_rope(self.k_pos(x)[:, None], pos, self.theta, self.scaling)  # (B,1,T,d_r)
        if cache is not None:
            cache.k.append(latent)
            cache.v.append(rpos)
            latent, rpos = cache.k.get(), cache.v.get()
        B, _, Tk, _ = latent.shape
        k = self._split(self.k_up(latent[:, 0]), self.heads)
        v = self._split(self.v_up(latent[:, 0]), self.heads)
        q_pos = apply_rope(self._split(self.q_pos(x), self.heads), pos, self.theta, self.scaling)
        q = torch.cat([q, q_pos], dim=-1)
        k = torch.cat([k, rpos.expand(B, self.heads, Tk, self.d_r)], dim=-1)
        y = self._attend(q, k, v, start, cache, padding, shared=True)
        if cache is not None:
            self._trim(cache, T)
        return y

    def _window_low(self, start, T, device):
        """Lowest entry visible to each query in a local layer (patches j-w+1 .. j)."""
        unit = torch.arange(start, start + T, device=device) // self.m
        return ((unit - self.window + 1).clamp_min(0) * self.m)

    def _attend(self, q, k, v, start, cache, padding, shared=False):
        if not shared:
            k = repeat_kv(k, self.heads // self.kv_heads)
            v = repeat_kv(v, self.heads // self.kv_heads)
        B, T, Tk = q.shape[0], q.shape[2], k.shape[2]
        base = start + T - Tk                          # global index of k[:, :, 0]
        drop = self.dropout if self.training else 0.0
        if not self.causal:                            # source encoder
            mask = None
            idx = torch.arange(T, device=q.device)
            if not self.is_global:
                unit = idx // self.m
                mask = ((unit[:, None] - unit[None, :]).abs() < self.window)[None, None]
            if padding is not None:
                real = padding[:, None, None, :]
                mask = real if mask is None else mask & real
                mask = mask | torch.eye(T, dtype=torch.bool, device=q.device)[None, None]
            return sdpa(q, k, v, mask=mask, dropout=drop)
        if not self.is_global:
            low = (self._window_low(start, T, q.device) - base).clamp_min(0)
            return banded_attention(q, k, v, self.window * self.m, start - base,
                                    lowest=low[None].expand(B, -1), dropout=drop)
        if Tk == T:
            return sdpa(q, k, v, causal=True, dropout=drop)
        qpos = torch.arange(Tk - T, Tk, device=q.device)
        mask = torch.arange(Tk, device=q.device)[None, :] <= qpos[:, None]
        return sdpa(q, k, v, mask=mask[None, None], dropout=drop)

    def _trim(self, cache, T):
        cache.seen += T
        if not self.is_global and self.causal:
            keep = self.window * self.m                # enough for any later query
            cache.k.keep_last(keep)
            cache.v.keep_last(keep)
