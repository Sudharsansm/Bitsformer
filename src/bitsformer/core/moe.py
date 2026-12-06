"""Mixture of experts: each position uses only ``k`` of ``n`` feed-forward networks."""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import FeedForward


class MoEFeedForward(nn.Module):
    def __init__(self, dim, hidden, num_experts, k, aux_weight=0.01, dropout=0.0):
        super().__init__()
        self.k, self.aux_weight = k, aux_weight
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList(FeedForward(dim, hidden, dropout) for _ in range(num_experts))
        self.aux = None
        self.always_run = False                # sharded training: every process must run every expert
        self.last_use = None                   # fraction of positions sent to each expert

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        logits = self.router(flat).float()
        values, chosen = logits.topk(self.k, dim=-1)
        weights = values.softmax(-1).to(x.dtype)
        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            row, slot = (chosen == i).nonzero(as_tuple=True)
            if row.numel() or self.always_run:
                out = out.index_add(0, row, expert(flat[row]) * weights[row, slot, None])
        n = len(self.experts)
        use = torch.zeros_like(logits).scatter_(1, chosen, 1.0).mean(0) / self.k
        self.last_use = use.detach()
        # Switch-style load balancing: smallest when every expert gets an equal share
        self.aux = n * (logits.softmax(-1).mean(0) * use).sum() if self.training else None
        return out.reshape(shape)


def moe_loss(model):
    """Weighted load-balancing loss of the last forward (0 without experts)."""
    total = 0.0
    for module in model.modules():
        if isinstance(module, MoEFeedForward) and module.aux is not None:
            total = total + module.aux_weight * module.aux
            module.aux = None
    return total
