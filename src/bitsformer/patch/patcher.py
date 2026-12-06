"""The causal byte model that decides where patches end (3.2)."""
from __future__ import annotations

import torch.nn as nn

from ..core.base import PreTrainedModel
from ..core.config import PatcherConfig
from ..core.layers import LocalBlock, RMSNorm
from ..core.outputs import next_byte_loss


class Patcher(PreTrainedModel):
    """Small causal byte language model q_phi. Train it first, then freeze it (5.2 stage 1)."""

    config_class = PatcherConfig

    def __init__(self, config: PatcherConfig):
        super().__init__(config)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(
            LocalBlock(config.hidden_size, config.num_heads, config.window, config.rope_theta)
            for _ in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_size)
        self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.init_weights()

    def forward(self, input_ids, caches=None, start: int = 0):
        x = self.embed(input_ids)
        new = []
        for i, block in enumerate(self.blocks):
            x, c = block(x, start, None if caches is None else caches[i])
            new.append(c)
        return self.head(self.norm(x)), (None if caches is None else new)

    def compute_loss(self, input_ids, labels=None):
        logits, _ = self(input_ids)
        return next_byte_loss(logits, input_ids if labels is None else labels)
