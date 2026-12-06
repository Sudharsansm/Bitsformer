"""Vision front end."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoder.media import MediaEncoder


class VisionEncoder(MediaEncoder):
    """image: (B, C, H, W). video: (B, F, C, H, W). Linear or convolutional patch front end."""

    def __init__(self, config, kind: str = "image"):
        super().__init__(config, kind)
        c = config
        channels = c.num_channels
        self.stem = None
        if c.vision_stem == "conv":
            channels = 32
            self.stem = nn.Sequential(nn.Conv2d(c.num_channels, channels, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(channels, channels, 3, padding=1), nn.GELU())
        self.project = nn.Linear(channels * c.image_patch_size ** 2, c.hidden_size)
        side = c.image_size // c.image_patch_size
        self.row = nn.Parameter(torch.randn(side, c.hidden_size) * c.initializer_range)
        self.col = nn.Parameter(torch.randn(side, c.hidden_size) * c.initializer_range)
        if kind == "video":
            self.time = nn.Parameter(torch.randn(c.max_frames, c.hidden_size) * c.initializer_range)
        self._build_stack()

    def _image_patches(self, x):
        """(B,C,H,W) -> (B, rows*cols, d)."""
        c, p = self.config, self.config.image_patch_size
        B, C, H, W = x.shape
        if C != c.num_channels or H % p or W % p or max(H, W) > c.image_size:
            raise ValueError(f"expected {c.num_channels} channels and sides that are multiples of {p}, "
                             f"at most {c.image_size}; got {tuple(x.shape)}")
        if self.stem is not None:
            x = self.stem(x)
        y = self.project(F.unfold(x, p, stride=p).transpose(1, 2))
        position = (self.row[:H // p, None] + self.col[None, :W // p]).reshape(-1, y.shape[-1])
        return y + position

    def embed(self, values, attention_mask=None):
        if self.kind == "image":
            return self._image_patches(values), None
        c = self.config
        B, T, C, H, W = values.shape
        if T > c.max_frames:
            raise ValueError(f"at most {c.max_frames} frames")
        x = self._image_patches(values.reshape(B * T, C, H, W)).reshape(B, T, -1, c.hidden_size)
        return (x + self.time[None, :T, None]).reshape(B, -1, c.hidden_size), None
