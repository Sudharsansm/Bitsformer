"""Time series, tables and decision models."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.backbone import GlobalStack
from ..core.base import PreTrainedModel
from ..core.config import BitsformerConfig
from ..core.outputs import TaskOutput
from ..decoder.heads import _classification_loss, _init


def _flat(config):
    return BitsformerConfig.from_dict(config.to_dict(), latents_per_patch=1, memory_mode="none")


class BitsformerForTimeSeriesForecasting(PreTrainedModel):
    """past_values: (B, T, channels) -> next ``horizon`` steps. Each series is normalised by its own
    mean and spread and mapped back afterwards."""

    config_class = BitsformerConfig

    def __init__(self, config):
        super().__init__(config)
        c = config
        self.embed = nn.Linear(c.series_patch * c.series_channels, c.hidden_size)
        self.global_model = GlobalStack(_flat(c), causal=False)
        self.head = nn.Linear(c.hidden_size * 2, c.horizon * c.series_channels)
        _init(self, c.initializer_range)

    def forward(self, past_values, labels=None):
        c = self.config
        mean = past_values.mean(1, keepdim=True)
        std = past_values.std(1, keepdim=True, unbiased=False).clamp_min(1e-5)
        x = (past_values - mean) / std
        extra = (-x.shape[1]) % c.series_patch
        if extra:                                        # pad at the start, keep the newest values
            x = torch.cat([x[:, :1].expand(-1, extra, -1), x], 1)
        h = self.global_model(self.embed(x.reshape(x.shape[0], -1, c.series_patch * c.series_channels)))
        out = self.head(torch.cat([h[:, -1], h.mean(1)], -1)).reshape(-1, c.horizon, c.series_channels)
        forecast = out * std + mean
        loss = None
        if labels is not None:
            loss = F.mse_loss(out.float(), ((labels - mean) / std).float())
        return TaskOutput(loss=loss, logits=forecast)


class BitsformerForTabular(PreTrainedModel):
    """features: (B, state_dim) numbers, normalised by you. One token per column."""

    config_class = BitsformerConfig

    def __init__(self, config):
        super().__init__(config)
        c = config
        std = c.initializer_range
        self.column = nn.Parameter(torch.randn(c.state_dim, c.hidden_size) * std)
        self.value = nn.Parameter(torch.randn(c.state_dim, c.hidden_size) * std * 10)
        self.global_model = GlobalStack(_flat(c), causal=False)
        self.classifier = nn.Linear(c.hidden_size, c.num_labels)
        _init(self, std)

    def forward(self, features, labels=None):
        x = self.column + features[..., None] * self.value
        logits = self.classifier(self.global_model(x).mean(1))
        loss = None if labels is None else _classification_loss(logits, labels, self.config.problem_type)
        return TaskOutput(loss=loss, logits=logits)


class BitsformerForDecision(PreTrainedModel):
    """Decision-transformer style offline reinforcement learning with discrete actions.

    returns: (B, T) return still to collect, states: (B, T, state_dim), actions: (B, T).
    logits[:, t] predicts action t from everything up to state t. num_labels = number of actions."""

    config_class = BitsformerConfig

    def __init__(self, config):
        super().__init__(config)
        c = config
        self.embed_return = nn.Linear(1, c.hidden_size)
        self.embed_state = nn.Linear(c.state_dim, c.hidden_size)
        self.embed_action = nn.Embedding(c.num_labels, c.hidden_size)
        self.global_model = GlobalStack(_flat(c), causal=True)
        self.head = nn.Linear(c.hidden_size, c.num_labels)
        _init(self, c.initializer_range)
        nn.init.normal_(self.embed_action.weight, std=c.initializer_range)

    def forward(self, returns, states, actions, labels=None):
        B, T = actions.shape
        tokens = torch.stack([self.embed_return(returns[..., None]), self.embed_state(states),
                              self.embed_action(actions.clamp_min(0))], 2).reshape(B, 3 * T, -1)
        logits = self.head(self.global_model(tokens)[:, 1::3])
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100)
        return TaskOutput(loss=loss, logits=logits)

    @torch.no_grad()
    def act(self, returns, states, past_actions):
        """past_actions has one item fewer than states. Returns the next action."""
        self.eval()
        a = torch.cat([past_actions, past_actions.new_zeros(past_actions.shape[0], 1)], 1)
        return self(returns, states, a).logits[:, -1].argmax(-1)
