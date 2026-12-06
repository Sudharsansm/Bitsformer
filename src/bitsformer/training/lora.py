"""LoRA: freeze the model and train small low-rank additions to chosen linear layers."""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down")


# layers that a task model adds on top of a language model: never pretrained, so always trainable
NEW_PARTS = ("classifier", "span", "score", "projection", "bitsformer.up", "bitsformer.byte_layers",
             "bitsformer.norm")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(r, base.in_features, dtype=base.weight.dtype, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, r, dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.a.to(x.dtype), self.b.to(x.dtype)
        return self.base(x) + F.linear(F.linear(self.dropout(x), a), b) * self.scale


def _linears(model, targets):
    for parent_name, parent in model.named_modules():
        if "patcher" in parent_name or isinstance(parent, LoRALinear):
            continue
        for name, child in parent.named_children():
            full = f"{parent_name}.{name}" if parent_name else name
            if _is_new(model, full):
                continue
            if name in targets and isinstance(child, nn.Linear):
                yield parent, name, child


def _is_new(model, name):
    parts = NEW_PARTS
    if hasattr(model, "bitsformer"):                    # encoder task models: their lm_head is new too
        parts = parts + ("lm_head",)
    return any(name == p or name.startswith(p + ".") for p in parts)


def apply_lora(model, r: int = 8, alpha: float = 16, targets=TARGETS, dropout: float = 0.0):
    """Freezes everything, adds LoRA to ``targets``. Returns the number of trainable parameters."""
    if getattr(model, "lora_config", None):
        raise ValueError("this model already has LoRA")
    if r < 1:
        raise ValueError("rank must be >= 1")
    for p in model.parameters():
        p.requires_grad_(False)
    found = list(_linears(model, targets))
    if not found:
        raise ValueError(f"no linear layer is named any of {targets}")
    for parent, name, child in found:
        setattr(parent, name, LoRALinear(child, r, alpha, dropout))
    for name, p in model.named_parameters():
        if _is_new(model, name):
            p.requires_grad_(True)
    model.lora_config = {"r": r, "alpha": alpha, "targets": list(targets), "dropout": dropout}
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def adapter_state(model) -> dict:
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {n: p.detach().cpu().contiguous() for n, p in model.named_parameters() if n in names}


def save_adapter(model, folder: str) -> None:
    if not getattr(model, "lora_config", None):
        raise ValueError("the model has no LoRA adapter")
    os.makedirs(folder, exist_ok=True)
    save_file(adapter_state(model), os.path.join(folder, "adapter.safetensors"))
    with open(os.path.join(folder, "adapter_config.json"), "w") as f:
        json.dump(model.lora_config, f, indent=2)


def load_adapter_weights(model, folder: str) -> None:
    state = load_file(os.path.join(folder, "adapter.safetensors"))
    params = dict(model.named_parameters())
    expected = {n for n, p in params.items() if p.requires_grad}
    if set(state) != expected:
        raise ValueError("the adapter does not fit this model")
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value)


def load_adapter(model, folder: str):
    """Add a saved adapter to the base model it was trained on."""
    with open(os.path.join(folder, "adapter_config.json")) as f:
        apply_lora(model, **json.load(f))
    load_adapter_weights(model, folder)
    return model.eval()


@torch.no_grad()
def merge_lora(model):
    """Fold the adapter into the weights and remove the extra layers."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                child.base.weight += (child.b @ child.a) * child.scale
                setattr(parent, name, child.base)
    model.lora_config = None
    for p in model.parameters():
        p.requires_grad_(True)
    if hasattr(model, "model") and hasattr(model.model, "set_patcher_frozen"):
        model.model.set_patcher_frozen(model.config.freeze_patcher)
    return model.eval()
