"""The built-in output heads for ``build_model``."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.model import BitsformerModel
from ..core.outputs import TaskOutput, next_byte_loss
from ..core.registry import register_head
from .heads import _classification_loss, _init


def mean_pool(latents, real):
    weight = real[..., None].to(latents.dtype)
    return (latents * weight).sum(1) / weight.sum(1).clamp_min(1)


class ClassificationHead(nn.Module):
    """num_labels scores per example. problem_type in the config selects the loss."""

    def __init__(self, config):
        super().__init__()
        self.problem_type = config.problem_type
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        _init(self, config.initializer_range)

    def forward(self, latents, real, labels=None):
        logits = self.classifier(mean_pool(latents, real))
        loss = None if labels is None else _classification_loss(logits, labels, self.problem_type)
        return TaskOutput(loss=loss, logits=logits)


class EmbeddingHead(nn.Module):
    """Unit-length vector. labels (optional): a second batch of vectors to match (contrastive)."""

    def __init__(self, config):
        super().__init__()
        self.projection = nn.Linear(config.hidden_size, config.hidden_size)
        _init(self, config.initializer_range)

    def forward(self, latents, real, labels=None):
        vectors = F.normalize(self.projection(mean_pool(latents, real)).float(), dim=-1)
        loss = None
        if labels is not None:
            scores = vectors @ F.normalize(labels.float(), dim=-1).T / 0.05
            loss = F.cross_entropy(scores, torch.arange(len(vectors), device=vectors.device))
        return TaskOutput(loss=loss, logits=vectors, embeddings=vectors)


class VectorHead(nn.Module):
    """``horizon * series_channels`` numbers: forecasting or any regression of a vector."""

    def __init__(self, config):
        super().__init__()
        self.shape = (config.horizon, config.series_channels)
        self.out = nn.Linear(config.hidden_size, config.horizon * config.series_channels)
        _init(self, config.initializer_range)

    def forward(self, latents, real, labels=None):
        values = self.out(mean_pool(latents, real)).reshape(-1, *self.shape)
        loss = None if labels is None else F.mse_loss(values.float(), labels.float())
        return TaskOutput(loss=loss, logits=values)


class TextHead(nn.Module):
    """Writes bytes with the causal Bitsformer decoder, reading the latents by cross-attention."""

    def __init__(self, config):
        super().__init__()
        self.model = BitsformerModel(config, cross=True)
        self.lm_head = nn.Linear(config.local_hidden_size, config.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=config.initializer_range)

    def forward(self, latents, real, labels=None, decoder_input_ids=None, state=None):
        if decoder_input_ids is None:
            raise ValueError("a text output needs decoder_input_ids (see caption_batch)")
        out = self.model(decoder_input_ids, state=state, source=latents, source_mask=real)
        logits = self.lm_head(out.last_hidden_state)
        loss = None if labels is None else next_byte_loss(logits, labels, 1)
        return TaskOutput(loss=loss, logits=logits, num_patches=out.num_patches)


register_head("classification", ClassificationHead)
register_head("embedding", EmbeddingHead)
register_head("vector", VectorHead)
register_head("text", TextHead)
