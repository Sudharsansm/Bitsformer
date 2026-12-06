"""Audio front end."""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from ..encoder.media import MediaEncoder


class AudioEncoder(MediaEncoder):
    """(B, samples) raw waveform, cut into fixed frames. attention_mask: (B, samples), 1 = real."""

    def __init__(self, config, kind: str = "audio"):
        super().__init__(config, kind)
        self.project = nn.Linear(config.audio_frame_size, config.hidden_size)
        self._build_stack()

    def embed(self, values, attention_mask=None):
        size = self.config.audio_frame_size
        if values.shape[1] < size:
            values = F.pad(values, (0, size - values.shape[1]))
        extra = (-values.shape[1]) % size
        frames = F.pad(values, (0, extra)).reshape(values.shape[0], -1, size)
        real = None
        if attention_mask is not None:
            m = F.pad(attention_mask, (0, frames.shape[1] * size - attention_mask.shape[1]))
            real = m.reshape(m.shape[0], -1, size).any(-1)
        return self.project(frames), real
