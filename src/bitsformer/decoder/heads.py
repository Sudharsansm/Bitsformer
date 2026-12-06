"""Shared output-head helpers and losses."""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


def _classification_loss(logits, labels, problem_type):
    if problem_type == "regression":
        pred = logits.float().squeeze(-1) if logits.shape[-1] == 1 else logits.float()
        if pred.shape != labels.shape:
            raise ValueError(f"regression targets {tuple(labels.shape)} do not match outputs "
                             f"{tuple(pred.shape)}; set num_labels to the number of values")
        return F.mse_loss(pred, labels.float())
    if problem_type == "multi_label":
        return F.binary_cross_entropy_with_logits(logits.float(), labels.float())
    return F.cross_entropy(logits.float(), labels)


def _init(module, std):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
