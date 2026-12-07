"""The causal language model."""
from __future__ import annotations

import torch.nn as nn

from ..core.base import PreTrainedModel
from ..core.config import BitsformerConfig
from ..core.model import BitsformerModel
from ..core.outputs import ModelOutput, next_byte_loss


def check_right_padding(mask, input_ids) -> None:
    if mask.shape != input_ids.shape:
        raise ValueError("attention_mask must have the same shape as input_ids")
    if bool((mask[:, 1:] > mask[:, :-1]).any()) or not bool(mask[:, 0].all()):
        raise ValueError("only padding on the right is supported")


class BitsformerLM(PreTrainedModel):
    """The full language model: next-byte logits and loss."""

    config_class = BitsformerConfig

    def __init__(self, config: BitsformerConfig):
        super().__init__(config)
        self.model = BitsformerModel(config)
        self.lm_head = nn.Linear(config.local_hidden_size, config.vocab_size, bias=False)
        self.multi_heads = nn.ModuleList(
            nn.Linear(config.local_hidden_size, config.vocab_size, bias=False)
            for _ in range(config.multi_byte_heads))
        for layer in (self.lm_head, *self.multi_heads):
            nn.init.normal_(layer.weight, std=config.initializer_range)

    def load_patcher(self, folder_or_model):
        self.model.load_patcher(folder_or_model)

    def forward(self, input_ids, labels=None, state=None, use_cache=False, label_smoothing: float = 0.0,
                retrieval_loss_weight: float = 0.0, multi_byte_weight: float = 0.3,
                attention_mask=None) -> ModelOutput:
        """``attention_mask`` (1 = real byte) allows padding on the RIGHT only; padded places add no loss."""
        if attention_mask is not None:
            check_right_padding(attention_mask, input_ids)
            if labels is not None:
                labels = labels.masked_fill(attention_mask == 0, -100)
        measure = retrieval_loss_weight > 0 and labels is not None
        compressing = [lay.attn for lay in self.model.global_model.layers if lay.attn.compressor is not None]
        for attn in compressing:
            attn.measure_retrieval, attn.retrieval_loss = measure, None
        out = self.model(input_ids, state=state, use_cache=use_cache)
        hidden = out.last_hidden_state
        out.logits = self.lm_head(hidden)
        out.aux_losses = {}
        if labels is not None:
            out.loss = next_byte_loss(out.logits, labels, 1, label_smoothing)
            out.aux_losses["next_byte"] = out.loss.detach()
            if len(self.multi_heads):
                extra = sum(next_byte_loss(head(hidden), labels, k + 2, label_smoothing)
                            for k, head in enumerate(self.multi_heads)) / len(self.multi_heads)
                out.aux_losses["multi_byte"] = extra.detach()
                out.loss = out.loss + multi_byte_weight * extra
            values = [a.retrieval_loss for a in compressing if a.retrieval_loss is not None]
            if values:
                retrieval = sum(values) / len(values)
                out.aux_losses["retrieval"] = retrieval.detach()
                out.loss = out.loss + retrieval_loss_weight * retrieval
        return out

    def draft_heads(self, hidden_last):
        """Logits for the bytes 2, 3, ... positions ahead (used as a drafter)."""
        return [head(hidden_last) for head in self.multi_heads]

    def new_cache(self, bits=None):
        return self.model.new_cache(bits)

    def generate(self, input_ids, **kwargs):
        from ..inference.generation import generate_ids
        return generate_ids(self, input_ids, **kwargs)
