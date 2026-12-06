"""Image and video classification."""
from __future__ import annotations

import torch.nn as nn

from ..core.base import PreTrainedModel
from ..core.config import BitsformerConfig
from ..core.outputs import TaskOutput
from ..decoder.heads import _classification_loss, _init
from ..encoder.media import media_encoder


class _MediaClassifier(PreTrainedModel):
    config_class = BitsformerConfig
    kind = "image"
    input_name = "pixel_values"

    def __init__(self, config: BitsformerConfig):
        super().__init__(config)
        self.media = media_encoder(config, self.kind)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        _init(self, config.initializer_range)

    def _run(self, values, attention_mask, labels):
        latents, real = self.media(values, attention_mask)
        weight = real[..., None].to(latents.dtype)
        logits = self.classifier((latents * weight).sum(1) / weight.sum(1).clamp_min(1))
        loss = None if labels is None else _classification_loss(logits, labels, self.config.problem_type)
        return TaskOutput(loss=loss, logits=logits)


class BitsformerForImageClassification(_MediaClassifier):
    def forward(self, pixel_values, labels=None):
        return self._run(pixel_values, None, labels)


class BitsformerForVideoClassification(_MediaClassifier):
    kind, input_name = "video", "pixel_values"

    def forward(self, pixel_values, labels=None):
        return self._run(pixel_values, None, labels)
