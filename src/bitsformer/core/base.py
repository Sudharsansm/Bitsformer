"""Base model class: initialisation, saving, loading."""
from __future__ import annotations

import os

import torch.nn as nn
from safetensors.torch import load_model, save_model

from .devices import pick_device


WEIGHTS_NAME = "model.safetensors"


class PreTrainedModel(nn.Module):
    config_class = None

    def __init__(self, config):
        super().__init__()
        self.config = config

    def init_weights(self):
        std = self.config.initializer_range
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=std)
        for module in self.modules():
            if hasattr(module, "reset_parameters") and type(module).__name__ == "Compressor":
                module.reset_parameters()

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def save_pretrained(self, folder: str) -> None:
        os.makedirs(folder, exist_ok=True)
        self.config.save_pretrained(folder, type(self).__name__)
        save_model(self, os.path.join(folder, WEIGHTS_NAME))

    @classmethod
    def from_pretrained(cls, folder: str, device="cpu", **overrides):
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"No saved model folder at {folder!r} (nothing is downloaded)")
        config = cls.config_class.from_pretrained(folder, **overrides)
        model = cls(config)
        if getattr(config, "weight_bits", 16) == 8:
            from ..deploy.quantization import replace_linears

            replace_linears(model)
        path = os.path.join(folder, WEIGHTS_NAME)
        missing, unexpected = load_model(model, path, strict=False)
        # paper 5.2 stage 3: a model trained without the hierarchical memory may switch it on; the new
        # compressor weights start as plain mean pooling. Nothing else may be absent.
        added = cls.config_class.from_pretrained(folder)
        new_memory = (getattr(config, "memory_mode", "none") == "tiered"
                      and getattr(added, "memory_mode", "none") == "none")
        bad = [k for k in missing if not (new_memory and ".compressor." in k)]
        if bad or unexpected:
            raise RuntimeError(f"{folder} does not match this model: missing {bad[:5]}, "
                               f"unexpected {list(unexpected)[:5]}")
        return model.to(pick_device(device)).eval()

    def gradient_checkpointing_enable(self, enabled: bool = True):
        for module in self.modules():
            if hasattr(module, "checkpoint"):
                module.checkpoint = enabled

    @property
    def device(self):
        return next(self.parameters()).device
