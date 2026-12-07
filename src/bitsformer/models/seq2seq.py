"""Encoder-decoder."""
from __future__ import annotations

import torch.nn as nn

from ..core.base import PreTrainedModel
from ..core.config import BitsformerConfig
from ..core.model import BitsformerModel
from ..core.outputs import ModelOutput, next_byte_loss
from ..encoder.source import BitsformerSourceEncoder


class BitsformerForConditionalGeneration(PreTrainedModel):
    """Encoder-decoder for translation, summarisation and similar tasks."""

    config_class = BitsformerConfig

    def __init__(self, config: BitsformerConfig):
        config.is_encoder_decoder = True
        if config.memory_mode == "tiered":
            raise ValueError("tiered memory is not supported for the encoder-decoder")
        super().__init__(config)
        self.model = BitsformerModel(config, cross=True)
        self.source_encoder = BitsformerSourceEncoder(config, self.model.patcher)
        for module in self.source_encoder.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=config.initializer_range)
        self.lm_head = nn.Linear(config.local_hidden_size, config.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=config.initializer_range)

    def load_patcher(self, folder_or_model):
        self.model.load_patcher(folder_or_model)

    def encode(self, input_ids, attention_mask=None):
        return self.source_encoder(input_ids, attention_mask)

    def forward(self, input_ids=None, decoder_input_ids=None, attention_mask=None, labels=None,
                encoder_outputs=None, state=None, use_cache=False, label_smoothing: float = 0.0) -> ModelOutput:
        source, source_mask = encoder_outputs or self.encode(input_ids, attention_mask)
        out = self.model(decoder_input_ids, state=state, use_cache=use_cache,
                         source=source, source_mask=source_mask)
        out.logits = self.lm_head(out.last_hidden_state)
        if labels is not None:
            out.loss = next_byte_loss(out.logits, labels, 1, label_smoothing)
        return out

    def new_cache(self, bits=None):
        return self.model.new_cache(bits)

    def generate(self, input_ids, **kwargs):
        from ..inference.generation import generate_conditional
        return generate_conditional(self, input_ids, **kwargs)
