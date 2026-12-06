"""Text-to-speech."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..core.base import PreTrainedModel
from ..core.config import BitsformerConfig
from ..core.outputs import TaskOutput
from ..decoder.heads import _init
from ..encoder.bidirectional import BitsformerEncoderModel


class BitsformerForTextToSpeech(PreTrainedModel):
    """Every input byte produces ``frames_per_byte`` audio frames (fixed duration: a simplification;
    natural speech needs a duration model and a vocoder). labels: waveform (B, samples)."""

    config_class = BitsformerConfig

    def __init__(self, config):
        super().__init__(config)
        self.bitsformer = BitsformerEncoderModel(config)
        self.head = nn.Linear(config.local_hidden_size, config.frames_per_byte * config.audio_frame_size)
        _init(self.head, config.initializer_range)

    def load_patcher(self, folder_or_model):
        from ..models.text import _TaskModel

        _TaskModel.load_patcher(self, folder_or_model)

    def forward(self, input_ids, attention_mask=None, labels=None):
        hidden = self.bitsformer(input_ids, attention_mask).last_hidden_state
        wave = self.head(hidden).flatten(1)
        loss = None
        if labels is not None:
            per = self.config.frames_per_byte * self.config.audio_frame_size
            mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
            real = mask.repeat_interleave(per, dim=1)
            n = min(wave.shape[1], labels.shape[1])
            error = (wave[:, :n].float() - labels[:, :n].float()).pow(2) * real[:, :n]
            loss = error.sum() / real[:, :n].sum().clamp_min(1)
        return TaskOutput(loss=loss, logits=wave)

    @torch.no_grad()
    def synthesize(self, text: str):
        """-> waveform (samples,). Play or save it at the sample rate of your training audio."""
        if not text:
            raise ValueError("empty text")
        self.eval()
        return self(torch.tensor([list(text.encode())], device=self.device)).logits[0]
