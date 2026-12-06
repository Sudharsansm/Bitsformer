"""Key-value caches of the global model.

Tensors are never changed in place, so ``snapshot()`` is cheap (used by speculative decoding).
One entry = one latent. ``m`` latents make one *unit* (one patch)."""
from __future__ import annotations

import copy

import torch


def quantize_int8(x):
    """Per-entry symmetric 8-bit quantisation. x: (..., dim) -> (int8, float16 scale)."""
    scale = (x.detach().abs().amax(-1, keepdim=True).float() / 127.0).clamp_min(1e-4).half()
    q = torch.round(x.float() / scale.float()).clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_int8(q, scale, dtype):
    return (q.float() * scale.float()).to(dtype)


class Store:
    """A growing stack of (B, heads, T, dim) tensors, optionally kept in 8 bits."""

    def __init__(self, bits: int = 16):
        self.bits = bits
        self.data = None
        self.scale = None
        self.dtype = None

    def __len__(self):
        return 0 if self.data is None else self.data.shape[2]

    def append(self, x):
        self.dtype = x.dtype
        if self.bits == 8:
            q, s = quantize_int8(x)
            self.data = q if self.data is None else torch.cat([self.data, q], 2)
            self.scale = s if self.scale is None else torch.cat([self.scale, s], 2)
        else:
            self.data = x if self.data is None else torch.cat([self.data, x], 2)

    def get(self):
        if self.data is None:
            return None
        return dequantize_int8(self.data, self.scale, self.dtype) if self.bits == 8 else self.data

    def keep_last(self, n: int):
        if self.data is not None and self.data.shape[2] > n:
            self.data = self.data[:, :, self.data.shape[2] - n:]
            if self.scale is not None:
                self.scale = self.scale[:, :, self.scale.shape[2] - n:]

    def nbytes(self) -> int:
        total = 0
        for t in (self.data, self.scale):
            if t is not None:
                total += t.numel() * t.element_size()
        return total


class LayerCache:
    """Cache of one global-model layer."""

    def __init__(self, bits: int = 16):
        self.seen = 0                  # entries appended since the start (absolute position)
        self.k = Store(bits)           # exact keys (or the MLA latent)
        self.v = Store(bits)           # exact values (or the MLA positional keys)
        # tiered memory
        self.chunks_done = 0           # chunks already moved out of the exact window
        self.sum_k = None              # tier 2 summaries, (B, kv_heads, chunks_done, dim)
        self.sum_v = None
        self.slow = []                 # tier 3: [(k, v)] full chunks kept in slow memory

    def nbytes(self) -> int:
        """Fast-memory bytes (tier 3 slow memory is reported by ``slow_nbytes``)."""
        total = self.k.nbytes() + self.v.nbytes()
        for t in (self.sum_k, self.sum_v):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def slow_nbytes(self) -> int:
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in self.slow)

    def clone(self):
        c = copy.copy(self)
        c.k, c.v = copy.copy(self.k), copy.copy(self.v)
        c.slow = list(self.slow)
        return c


class BitsformerCache:
    """Everything needed to continue reading/writing one sequence."""

    def __init__(self, num_layers: int, bits: int = 16, local_bits: int = 16):
        self.layers = [LayerCache(bits) for _ in range(num_layers)]
        # byte-level state
        self.length = 0                # bytes consumed
        self.patcher = None            # patcher layer caches
        self.last_logits = None        # patcher prediction after the last byte
        self.patch_len = 0             # bytes in the unfinished patch
        self.closed_last = True        # did the last byte close its patch?
        self.encoder = None            # local encoder layer caches
        self.decoder = None            # local decoder layer caches
        self.open_h = None             # encoder states of the unfinished patch
        self.prev_bytes = None         # last two bytes (n-gram embeddings)
        self.patch_start = 0           # absolute start of the unfinished patch
        self.patches_done = 0
        self.units_done = 0            # global units processed (start unit included)
        self.last_h = None             # global output of the newest unit, (B, m, d)

    def snapshot(self):
        c = copy.copy(self)
        c.layers = [layer.clone() for layer in self.layers]
        for name in ("patcher", "encoder", "decoder"):
            value = getattr(self, name)
            if value is not None:
                setattr(c, name, [dict(d) for d in value])
        return c

    def kv_nbytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers)

    def slow_nbytes(self) -> int:
        return sum(layer.slow_nbytes() for layer in self.layers)
