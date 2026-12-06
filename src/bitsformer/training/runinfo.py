"""What every run records (3.9, Appendix B)."""
from __future__ import annotations

import json
import os
import platform
import sys

import torch


def run_info(model, args=None, data: dict | None = None, extra: dict | None = None) -> dict:
    cfg = model.config
    parts = {name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()}
    if hasattr(model, "model"):
        parts.update({f"model.{n}": sum(p.numel() for p in c.parameters())
                      for n, c in model.model.named_children()})
    info = {
        "config": cfg.to_dict(),
        "head_dim": getattr(cfg, "head_dim", None),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "parameters_by_module": parts,
        "precision": str(next(model.parameters()).dtype),
        "software": {"python": sys.version.split()[0], "torch": torch.__version__},
        "hardware": {"platform": platform.platform(), "cpu_count": os.cpu_count(),
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
    }
    if type(model).__name__ in ("BitsformerLM", "DenseLM") and args is not None:
        info["memory"] = _cache_memory(model, args if isinstance(args, dict) else vars(args), extra)
    try:
        import resource

        info["process_peak_rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # KB on Linux
    except ImportError:
        pass
    if torch.cuda.is_available():
        info["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    if args is not None:
        info["training_arguments"] = args if isinstance(args, dict) else vars(args)
    if data:
        info["data"] = data
    info.update(extra or {})
    return info


def _cache_memory(model, args: dict, extra: dict | None) -> dict:
    """Arithmetic KV-cache size at the training context length, using the patch size seen in training."""
    from ..evaluation.cost import kv_cache_bytes

    seq_len, rho = args.get("seq_len", 256), None
    if args.get("context_stages"):
        seq_len = int(args["context_stages"].split(",")[-1].split(":")[0])
    if type(model).__name__ == "BitsformerLM":
        history = [h for h in (extra or {}).get("history", []) if h.get("patches_seen")]
        rho = history[-1]["bytes_seen"] / history[-1]["patches_seen"] if history else 1.0
    sizes = kv_cache_bytes(model.config, seq_len if rho is None else round(seq_len / rho))
    return {"context_bytes": seq_len, "bytes_per_patch": rho, "kv_cache_bytes_estimate": sizes["fast"],
            "slow_memory_bytes_estimate": sizes["slow"]}


def save_run_info(folder: str, info: dict) -> None:
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)


def shape_table(model) -> list:
    """Parameter-shape documentation: (name, shape, count)."""
    return [(n, tuple(p.shape), p.numel()) for n, p in model.named_parameters()]
