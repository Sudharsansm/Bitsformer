"""Text-understanding body: one vector per byte, both directions."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..attention.window import WindowBlock
from ..core.base import PreTrainedModel
from ..core.config import BitsformerConfig
from ..core.layers import RMSNorm
from ..core.outputs import TaskOutput
from ..core.tokenization import BOS_ID
from .source import BitsformerSourceEncoder
from ..patch.patcher import Patcher


MASK_ID = BOS_ID      # encoder models never read BOS, so id 257 marks a hidden byte


class BitsformerEncoderModel(PreTrainedModel):
    """Bidirectional body. Returns one vector per byte and one pooled vector per sequence."""

    config_class = BitsformerConfig

    def __init__(self, config: BitsformerConfig):
        if config.memory_mode == "tiered":
            raise ValueError("tiered memory is for causal models only")
        super().__init__(config)
        c = config
        self.patcher = Patcher(c.patcher_config())
        self.source = BitsformerSourceEncoder(c, self.patcher)
        self.up = nn.Linear(c.hidden_size, c.local_hidden_size, bias=False)
        self.byte_layers = nn.ModuleList(
            WindowBlock(c.local_hidden_size, c.local_num_heads, c.decoder_window, c.rope_theta, c.dropout)
            for _ in range(c.byte_layers))
        self.norm = RMSNorm(c.local_hidden_size)
        self.init_weights()
        self.set_patcher_frozen(c.freeze_patcher)

    def set_patcher_frozen(self, frozen: bool = True):
        self.config.freeze_patcher = frozen
        for p in self.patcher.parameters():
            p.requires_grad_(not frozen)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.freeze_patcher:
            self.patcher.eval()
        return self

    def forward(self, input_ids, attention_mask=None) -> TaskOutput:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        real_bytes = attention_mask.bool()
        patches, real_units, local, patch_of_byte = self.source(input_ids, attention_mask, return_bytes=True)
        B, T = input_ids.shape
        m = self.config.latents_per_patch
        per_patch = patches.reshape(B, -1, m, patches.shape[-1]).mean(2)
        index = patch_of_byte.clamp_max(per_patch.shape[1] - 1)
        x = local + self.up(torch.gather(per_patch, 1, index[..., None].expand(-1, -1, per_patch.shape[-1])))
        for layer in self.byte_layers:
            x = layer(x, real_bytes)
        hidden = self.norm(x)
        weight = real_units[..., None].to(patches.dtype)
        pooled = (patches * weight).sum(1) / weight.sum(1).clamp_min(1)
        return TaskOutput(last_hidden_state=hidden, pooled=pooled,
                          num_patches=real_units.sum(1) // m)
