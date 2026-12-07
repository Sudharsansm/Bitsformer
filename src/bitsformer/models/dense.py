"""Dense-attention baseline (A0)."""
from __future__ import annotations

import torch.nn as nn

from ..core.backbone import GlobalStack
from ..core.base import PreTrainedModel
from ..core.config import DenseConfig
from ..core.outputs import ModelOutput, next_byte_loss
from ..memory.cache import BitsformerCache


class DenseModel(PreTrainedModel):
    config_class = DenseConfig

    def __init__(self, config: DenseConfig):
        super().__init__(config)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.global_model = GlobalStack(config, all_global=True)
        self.init_weights()

    def new_cache(self, bits=None):
        return BitsformerCache(len(self.global_model.layers), bits or self.config.kv_cache_bits)

    def forward(self, input_ids, state=None, use_cache=False) -> ModelOutput:
        if use_cache and state is None:
            state = self.new_cache()
        start = 0 if state is None else state.length
        hidden = self.global_model(self.embed(input_ids), start=start,
                                   caches=None if state is None else state.layers)
        if state is not None:
            state.length = start + input_ids.shape[1]
        return ModelOutput(last_hidden_state=hidden, past=state)


class DenseLM(PreTrainedModel):
    config_class = DenseConfig

    def __init__(self, config: DenseConfig):
        super().__init__(config)
        self.model = DenseModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=config.initializer_range)

    def new_cache(self, bits=None):
        return self.model.new_cache(bits)

    def forward(self, input_ids, labels=None, state=None, use_cache=False,
                label_smoothing: float = 0.0, attention_mask=None) -> ModelOutput:
        if attention_mask is not None:
            from .language import check_right_padding

            check_right_padding(attention_mask, input_ids)
            if labels is not None:
                labels = labels.masked_fill(attention_mask == 0, -100)
        out = self.model(input_ids, state=state, use_cache=use_cache)
        out.logits = self.lm_head(out.last_hidden_state)
        if labels is not None:
            out.loss = next_byte_loss(out.logits, labels, 1, label_smoothing)
        return out

    def generate(self, input_ids, **kwargs):
        from ..inference.generation import generate_ids
        return generate_ids(self, input_ids, **kwargs)
