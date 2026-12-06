"""The built-in input encoders for ``build_model``. Each maps one kind of input to latents."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..core.backbone import GlobalStack
from ..core.config import BitsformerConfig
from ..core.registry import register_encoder
from ..core.tokenization import PAD_ID
from ..patch.patcher import Patcher
from .media import media_encoder
from .source import BitsformerSourceEncoder


def _linear_init(module, std):
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=std)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)


class TextInput(nn.Module):
    """Byte ids (B, T), right-padded with PAD -> adaptive patches -> latents."""

    def __init__(self, config: BitsformerConfig):
        super().__init__()
        self.patcher = Patcher(config.patcher_config())
        self.source = BitsformerSourceEncoder(config, self.patcher)
        _linear_init(self.source, config.initializer_range)
        for p in self.patcher.parameters():
            p.requires_grad_(not config.freeze_patcher)

    def train(self, mode: bool = True):
        super().train(mode)
        if not any(p.requires_grad for p in self.patcher.parameters()):
            self.patcher.eval()
        return self

    def forward(self, input_ids):
        return self.source(input_ids, (input_ids != PAD_ID).long())


class SeriesInput(nn.Module):
    """(B, T, series_channels) numbers; every ``series_patch`` steps become one latent."""

    def __init__(self, config):
        super().__init__()
        self.size = config.series_patch * config.series_channels
        self.config = config
        self.project = nn.Linear(self.size, config.hidden_size)
        flat = BitsformerConfig.from_dict(config.to_dict(), latents_per_patch=1, memory_mode="none")
        self.global_model = GlobalStack(flat, num_layers=config.source_layers, causal=False)
        _linear_init(self, config.initializer_range)

    def forward(self, values):
        extra = (-values.shape[1]) % self.config.series_patch
        if extra:
            values = torch.cat([values[:, :1].expand(-1, extra, -1), values], 1)
        x = self.global_model(self.project(values.reshape(values.shape[0], -1, self.size)))
        return x, torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)


class TableInput(nn.Module):
    """(B, state_dim) numbers; one latent per column."""

    def __init__(self, config):
        super().__init__()
        std = config.initializer_range
        self.column = nn.Parameter(torch.randn(config.state_dim, config.hidden_size) * std)
        self.value = nn.Parameter(torch.randn(config.state_dim, config.hidden_size) * std * 10)
        flat = BitsformerConfig.from_dict(config.to_dict(), latents_per_patch=1, memory_mode="none")
        self.global_model = GlobalStack(flat, num_layers=config.source_layers, causal=False)
        _linear_init(self, std)

    def forward(self, values):
        x = self.global_model(self.column + values[..., None] * self.value)
        return x, torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)


class SignalInput(nn.Module):
    """Image, video or audio front end plus global stack."""

    def __init__(self, config, kind):
        super().__init__()
        self.signal = media_encoder(config, kind)
        _linear_init(self.signal, config.initializer_range)

    def forward(self, values):
        return self.signal(values)


register_encoder("text", TextInput)
register_encoder("series", SeriesInput)
register_encoder("table", TableInput)
for _kind in ("image", "video", "audio"):
    register_encoder(_kind, lambda config, kind=_kind: SignalInput(config, kind))
