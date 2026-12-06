"""What models return, and the next-byte loss (Eq. 5)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..memory.cache import BitsformerCache


@dataclass
class ModelOutput:
    logits: torch.Tensor | None = None
    loss: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    past: BitsformerCache | None = None
    patch_starts: torch.Tensor | None = None
    num_patches: torch.Tensor | None = None
    aux_losses: dict | None = None


def next_byte_loss(logits, labels, shift: int = 1, label_smoothing: float = 0.0):
    """Mean NLL of predicting labels[:, t+shift] from logits[:, t] (Eq. 5)."""
    if logits.shape[1] <= shift:
        return logits.sum() * 0.0
    pred = logits[:, :-shift].reshape(-1, logits.shape[-1]).float()
    target = labels[:, shift:].reshape(-1)
    if not (target != -100).any():
        return pred.sum() * 0.0
    return F.cross_entropy(pred, target, ignore_index=-100, label_smoothing=label_smoothing)


@dataclass
class TaskOutput:
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    start_logits: torch.Tensor | None = None
    end_logits: torch.Tensor | None = None
    embeddings: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    pooled: torch.Tensor | None = None
    num_patches: torch.Tensor | None = None
