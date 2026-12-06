"""Input-specific encoders for signals."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..core.backbone import GlobalStack
from ..core.config import BitsformerConfig


class MediaEncoder(nn.Module):
    """Base of the signal encoders: a front end (``embed``) followed by the Bitsformer global stack,
    non-causal. ``forward`` returns (latents (B, L, d), real (B, L))."""

    def __init__(self, config: BitsformerConfig, kind: str):
        super().__init__()
        self.config, self.kind = config, kind

    def _build_stack(self):
        # one latent per signal position: the stack runs with one latent per unit
        flat = BitsformerConfig.from_dict(self.config.to_dict(), latents_per_patch=1, memory_mode="none")
        self.global_model = GlobalStack(flat, num_layers=self.config.source_layers, causal=False)

    def forward(self, values, attention_mask=None):
        x, real = self.embed(values, attention_mask)
        if real is None:
            real = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        return self.global_model(x, padding=real), real


def media_encoder(config: BitsformerConfig, kind: str) -> MediaEncoder:
    """kind: "image", "video" or "audio"."""
    if kind in ("image", "video"):
        from ..vision.frontend import VisionEncoder

        return VisionEncoder(config, kind)
    if kind == "audio":
        from ..audio.frontend import AudioEncoder

        return AudioEncoder(config, kind)
    raise ValueError(f"unknown media kind {kind!r}")
