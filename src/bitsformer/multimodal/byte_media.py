"""Generate images and audio as raw bytes ("a byte from everything"): the ordinary causal model
reads and writes pixel or 8-bit sample bytes. Only practical for very small signals."""
from __future__ import annotations

import torch

from ..core.tokenization import EOS_ID, PAD_ID, SEP_ID


def image_to_bytes(image) -> list:
    """uint8 (C, H, W) -> bytes, pixel by pixel, row by row."""
    if image.dtype != torch.uint8 or image.dim() != 3:
        raise ValueError("expected a uint8 tensor (channels, height, width)")
    return image.permute(1, 2, 0).flatten().tolist()


def audio_to_bytes(wave) -> list:
    """float waveform in [-1, 1] -> 8-bit mu-law samples."""
    x = wave.float().clamp(-1, 1)
    mu = torch.sign(x) * torch.log1p(255 * x.abs()) / torch.log(torch.tensor(256.0))
    return ((mu + 1) * 127.5).round().long().tolist()


def bytes_to_audio(values):
    mu = torch.tensor(values).float() / 127.5 - 1
    return torch.sign(mu) * (torch.pow(torch.tensor(256.0), mu.abs()) - 1) / 255


class ByteMediaCollator:
    """records: (caption string, list of bytes). The model learns the bytes after "caption SEP"."""

    def __call__(self, records):
        rows, labels = [], []
        for caption, data in records:
            head = list(caption.encode()) + [SEP_ID]
            body = list(data) + [EOS_ID]
            rows.append(head + body)
            labels.append([-100] * len(head) + body)
        width = max(map(len, rows))
        pad = lambda seqs, v: torch.tensor([s + [v] * (width - len(s)) for s in seqs])
        return {"input_ids": pad(rows, PAD_ID), "labels": pad(labels, -100)}


@torch.no_grad()
def generate_bytes(model, caption: str, length: int, temperature: float = 0.0, top_k: int = 0,
                   generator=None) -> list:
    """Exactly ``length`` data bytes for a caption."""
    from ..inference.generation import generate_ids

    prompt = list(caption.encode()) + [SEP_ID]
    ids = generate_ids(model, torch.tensor([prompt]), max_new_bytes=length, temperature=temperature,
                       top_k=top_k, eos_token_id=None, generator=generator, banned=(256, 257, 258, 259))
    return ids[0, len(prompt):].tolist()


def generate_image(model, caption: str, shape, **kwargs):
    """-> uint8 (C, H, W)."""
    C, H, W = shape
    data = generate_bytes(model, caption, C * H * W, **kwargs)
    return torch.tensor(data, dtype=torch.uint8).reshape(H, W, C).permute(2, 0, 1)
