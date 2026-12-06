"""Chat about one or several images."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..core.tokenization import EOS_ID
from ..inference.chat_format import encode_chat
from .media_text import _MediaToText


class BitsformerForVisionChat(_MediaToText):
    """Chat about one or several images. Images are read through cross-attention; the text refers to
    them as "image 1", "image 2" (they are not placed inline between the words)."""

    def __init__(self, config):
        super().__init__(config)
        # Unit scale, like the normalised image latents it is added to. At initializer_range (0.02) the
        # model could not tell the images apart.
        self.image_index = nn.Parameter(torch.randn(config.max_images, config.hidden_size))

    def encode(self, pixel_values, attention_mask=None):
        """(B, N, C, H, W) or (B, C, H, W)."""
        if pixel_values.dim() == 4:
            pixel_values = pixel_values[:, None]
        B, N = pixel_values.shape[:2]
        if N > self.config.max_images:
            raise ValueError(f"at most {self.config.max_images} images")
        x, real = self.media(pixel_values.flatten(0, 1))
        x = x.reshape(B, N, -1, x.shape[-1]) + self.image_index[None, :N, None].to(x.dtype)
        return x.flatten(1, 2), real.reshape(B, -1)

    def forward(self, pixel_values=None, decoder_input_ids=None, labels=None, encoder_outputs=None,
                state=None, label_smoothing: float = 0.0):
        return self._run(pixel_values, None, decoder_input_ids, labels, encoder_outputs, state, label_smoothing)

    @torch.no_grad()
    def chat(self, pixel_values, messages, max_new_bytes: int = 128):
        if pixel_values.shape[0] != 1:
            raise ValueError("chat handles one conversation at a time")
        self.eval()
        source = self.encode(pixel_values.to(self.device))
        prompt, _ = encode_chat(messages, add_generation_prompt=True)
        state = self.new_cache()
        nxt = torch.tensor([prompt], device=self.device)
        reply = []
        for _ in range(max_new_bytes):
            logits = self(decoder_input_ids=nxt, encoder_outputs=source, state=state).logits[0, -1, :256 + 3]
            logits[[256, 257]] = float("-inf")
            token = int(logits.argmax())
            if token == EOS_ID:
                break
            reply.append(token)
            nxt = torch.tensor([[token]], device=self.device)
        return bytes(t for t in reply if t < 256).decode("utf-8", "replace")
