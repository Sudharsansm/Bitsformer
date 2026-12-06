"""8-bit weights. Saves memory and disk (about 4x on the replaced layers); it does NOT make
inference faster here, because weights are expanded again for each multiply."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Int8Linear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        w = linear.weight.detach()
        scale = (w.abs().amax(1, keepdim=True).float() / 127.0).clamp_min(1e-8)
        self.register_buffer("weight_int8", torch.round(w.float() / scale).clamp(-127, 127).to(torch.int8))
        self.register_buffer("weight_scale", scale)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    def forward(self, x):
        weight = (self.weight_int8.float() * self.weight_scale.float()).to(x.dtype)
        return F.linear(x, weight, None if self.bias is None else self.bias.to(x.dtype))


def replace_linears(model):
    """Replace every linear layer except the patcher's (patch boundaries must not move)."""
    for name, parent in list(model.named_modules()):
        if "patcher" in name:
            continue
        for child_name, child in list(parent.named_children()):
            if child_name != "patcher" and isinstance(child, nn.Linear):
                setattr(parent, child_name, Int8Linear(child))
    return model


def quantize_weights(model):
    """In place. For inference; save_pretrained / load keep the 8-bit form."""
    if getattr(model, "lora_config", None):
        raise ValueError("call merge_lora first")
    if model.config.weight_bits == 8:
        raise ValueError("already quantised")
    replace_linears(model)
    model.config.weight_bits = 8
    return model.eval()


def model_nbytes(model) -> int:
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() * t.element_size() for t in tensors)
