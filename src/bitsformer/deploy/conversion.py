"""Convert saved model folders: precision, plain PyTorch state dict, and back."""
from __future__ import annotations

import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
WEIGHTS = "model.safetensors"


def _copy_side_files(source, target):
    os.makedirs(target, exist_ok=True)
    for name in ("config.json", "subword.json"):
        if os.path.isfile(os.path.join(source, name)):
            shutil.copy(os.path.join(source, name), os.path.join(target, name))


def convert_precision(source: str, target: str, dtype: str = "bf16") -> dict:
    """Smaller files. Loading copies the values into the model's fp32 parameters again."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {sorted(DTYPES)}")
    if os.path.abspath(source) == os.path.abspath(target):
        raise ValueError("write to a different folder")
    path = os.path.join(source, WEIGHTS)
    state = load_file(path)
    _copy_side_files(source, target)
    save_file({k: v.to(DTYPES[dtype]) if v.is_floating_point() else v for k, v in state.items()},
              os.path.join(target, WEIGHTS))
    return {"bytes_before": os.path.getsize(path),
            "bytes_after": os.path.getsize(os.path.join(target, WEIGHTS))}


def to_pytorch(source: str, path: str) -> None:
    """A single file {"config": dict, "state_dict": tensors} for use with torch.load."""
    with open(os.path.join(source, "config.json")) as f:
        config = json.load(f)
    torch.save({"config": config, "state_dict": load_file(os.path.join(source, WEIGHTS))}, path)


def from_pytorch(path: str, target: str) -> None:
    data = torch.load(path, map_location="cpu", weights_only=True)
    os.makedirs(target, exist_ok=True)
    with open(os.path.join(target, "config.json"), "w") as f:
        json.dump(data["config"], f, indent=2)
    save_file({k: v.contiguous() for k, v in data["state_dict"].items()}, os.path.join(target, WEIGHTS))
