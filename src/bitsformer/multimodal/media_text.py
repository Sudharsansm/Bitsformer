"""Image / video / audio in, text out, through cross-attention."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..core.base import PreTrainedModel
from ..core.config import BitsformerConfig
from ..core.model import BitsformerModel
from ..core.outputs import ModelOutput, next_byte_loss
from ..decoder.heads import _init
from ..encoder.media import media_encoder


class _MediaToText(PreTrainedModel):
    config_class = BitsformerConfig
    kind = "image"

    def __init__(self, config: BitsformerConfig):
        if config.memory_mode == "tiered" or config.latents_per_patch < 1:
            raise ValueError("tiered memory is not supported for media-to-text")
        super().__init__(config)
        self.model = BitsformerModel(config, cross=True)
        self.media = media_encoder(config, self.kind)
        _init(self.media, config.initializer_range)
        self.lm_head = nn.Linear(config.local_hidden_size, config.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=config.initializer_range)

    def load_patcher(self, folder_or_model):
        self.model.load_patcher(folder_or_model)

    def new_cache(self, bits=None):
        return self.model.new_cache(bits)

    def encode(self, values, attention_mask=None):
        return self.media(values, attention_mask)

    def _run(self, values, mask, decoder_input_ids, labels, encoder_outputs, state, label_smoothing):
        source, real = encoder_outputs or self.encode(values, mask)
        out = self.model(decoder_input_ids, state=state, source=source, source_mask=real)
        logits = self.lm_head(out.last_hidden_state)
        loss = None if labels is None else next_byte_loss(logits, labels, 1, label_smoothing)
        return ModelOutput(logits=logits, loss=loss, past=out.past, num_patches=out.num_patches)

    @torch.no_grad()
    def generate(self, values, prompt: str = "", attention_mask=None, **kwargs):
        """One image / video / waveform (batch of 1). prompt: e.g. a question for visual QA."""
        from ..inference.generation import decode_from_source
        from ..core.tokenization import SEP_ID

        if values.shape[0] != 1:
            raise ValueError("generate handles one input at a time")
        self.eval()
        question = list(prompt.encode()) + [SEP_ID] if prompt else []
        return decode_from_source(self, self.encode(values.to(self.device), attention_mask), question, **kwargs)


class BitsformerForImageToText(_MediaToText):
    """Captioning, and visual question answering with a prompt."""

    def forward(self, pixel_values=None, decoder_input_ids=None, labels=None, encoder_outputs=None,
                state=None, label_smoothing: float = 0.0):
        return self._run(pixel_values, None, decoder_input_ids, labels, encoder_outputs, state, label_smoothing)


class BitsformerForVideoToText(BitsformerForImageToText):
    kind = "video"


class BitsformerForSpeechToText(_MediaToText):
    kind = "audio"

    def forward(self, input_values=None, decoder_input_ids=None, labels=None, attention_mask=None,
                encoder_outputs=None, state=None, label_smoothing: float = 0.0):
        return self._run(input_values, attention_mask, decoder_input_ids, labels, encoder_outputs, state,
                         label_smoothing)
