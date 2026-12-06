"""Softmax attention primitives: RoPE, full, causal and banded (sliding window)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def apply_rope(x, positions, theta: float = 10000.0, scaling: float = 1.0):
    """x: (B, heads, T, dim); positions: (T,) or (B, T)."""
    dim = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, dim, 2, device=x.device).float() / dim)
    ang = (positions.float() / scaling)[..., None] * inv          # (..., T, dim/2)
    if ang.dim() == 2:
        ang = ang[None]
    ang = ang[:, None]                                            # (B or 1, 1, T, dim/2)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def repeat_kv(x, n_rep: int):
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=1)


def sdpa(q, k, v, mask=None, causal=False, dropout=0.0):
    """softmax(QK^T / sqrt(d)) V. ``mask``: True = may attend."""
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, dropout_p=dropout)


def banded_attention(q, k, v, band: int, offset: int, lowest=None, dropout=0.0):
    """Causal sliding-window attention with cost O(Tq * band).

    k, v cover positions 0..Tk-1; the queries are positions offset..offset+Tq-1.
    A query at position p sees keys max(p-band+1, lowest[p]) .. p.
    lowest: optional (B, Tq) long tensor (used to stay inside a patch). A key at p is always allowed.
    """
    Tq, Tk = q.shape[2], k.shape[2]
    block = max(band, 64)
    out = []
    for s in range(0, Tq, block):
        e = min(s + block, Tq)
        qpos = torch.arange(offset + s, offset + e, device=q.device)
        k0 = max(0, offset + s - band + 1)
        k1 = min(Tk, offset + e)
        kpos = torch.arange(k0, k1, device=q.device)
        mask = (kpos[None, :] <= qpos[:, None]) & (kpos[None, :] > qpos[:, None] - band)
        mask = mask[None, None]
        if lowest is not None:
            low = torch.minimum(lowest[:, s:e], qpos[None, :])
            mask = mask & (kpos[None, None, :] >= low[:, :, None])[:, None]
        out.append(sdpa(q[:, :, s:e], k[:, :, k0:k1], v[:, :, k0:k1], mask=mask, dropout=dropout))
    return torch.cat(out, dim=2)
