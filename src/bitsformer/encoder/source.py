"""Bidirectional encoder over source patches (3.7)."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..core.backbone import GlobalStack
from ..core.config import BitsformerConfig
from ..core.tokenization import PAD_ID
from .byte import LocalEncoder
from ..patch.boundaries import decide_boundaries, entropy_and_surprisal
from ..patch.patcher import Patcher


class BitsformerSourceEncoder(nn.Module):
    """Bidirectional encoder over source patches (same local/global layout, no causal mask)."""

    def __init__(self, config: BitsformerConfig, patcher: Patcher):
        super().__init__()
        self.config = config
        self._patcher = [patcher]                      # shared with the decoder, not registered twice
        self.encoder = LocalEncoder(config)
        self.global_model = GlobalStack(config, num_layers=config.source_layers, causal=False)

    def forward(self, input_ids, attention_mask=None, return_bytes: bool = False):
        cfg, m, device = self.config, self.config.latents_per_patch, input_ids.device
        B, T = input_ids.shape
        mask = input_ids.new_ones(B, T) if attention_mask is None else attention_mask
        lengths = mask.long().sum(1).tolist()
        patcher = self._patcher[0]
        logits = None
        if cfg.patcher_type != "fixed":
            with torch.no_grad(), torch.autocast(input_ids.device.type, enabled=False):
                logits, _ = patcher(input_ids)
        starts = torch.zeros(B, T, dtype=torch.bool, device=device)
        for b, n in enumerate(lengths):
            if n == 0:
                raise ValueError("empty source sequence")
            ent, sur = ([0.0] * n, [0.0] * n) if logits is None else \
                entropy_and_surprisal(logits[b, :n], input_ids[b, :n])
            s = decide_boundaries(input_ids[b, :n].tolist(), ent, sur, cfg)[0]
            starts[b, :n] = torch.tensor(s, device=device)
        positions = torch.arange(T, device=device).expand(B, T)
        patch_start = torch.cummax(torch.where(starts, positions, torch.zeros_like(positions)), 1).values
        prev = torch.full((B, 2), PAD_ID, dtype=input_ids.dtype, device=device)
        h, _ = self.encoder.encode(input_ids, prev, patch_start, 0, None)
        latents = []
        for b, n in enumerate(lengths):
            first = starts[b, :n].nonzero().flatten()
            ends = torch.cat([first[1:], first.new_tensor([n])])
            latents.append(self.encoder.pool_patches(h[b], first, ends - first))
        P = max(z.shape[0] for z in latents)
        seq = h.new_zeros(B, P, m, cfg.hidden_size)
        real = torch.zeros(B, P, m, dtype=torch.bool, device=device)
        for b, z in enumerate(latents):
            seq[b, :z.shape[0]] = z
            real[b, :z.shape[0]] = True
        seq, real = seq.reshape(B, P * m, -1), real.reshape(B, P * m)
        out = self.global_model(seq, padding=real)
        if not return_bytes:
            return out, real
        patch_of_byte = (starts.long().cumsum(1) - 1).clamp_min(0)
        return out, real, h, patch_of_byte
