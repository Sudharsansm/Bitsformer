"""Cost accounting (paper 4): operation counts and cache bytes. These are not speed predictions."""
from __future__ import annotations

import torch

from ..core.config import DenseConfig


def attention_pairs(n: int, rho: float, w: int, G: int, layers: int) -> dict:
    """Score pairs per head for ``layers`` layers, with the paper's rounding (local layer = P*w)."""
    config_like = lambda i: (i + 1) % G == 0 or i == layers - 1
    P = n / rho
    num_global = sum(config_like(i) for i in range(layers))
    ours = num_global * P * P + (layers - num_global) * P * min(w, P)
    dense = layers * n * n
    return {"patches": P, "global_layers": num_global, "bitsformer_pairs": ours,
            "dense_byte_pairs": dense, "ratio": dense / ours}


def worked_illustration() -> dict:
    """Section 4: n = 32,768, rho = 4 (assumed), w = 512, one global in four -> about 54x fewer pairs."""
    return attention_pairs(32768, 4, 512, 4, 4)


def table2(n: int, rho: float, w: int, d: int, d_kv: int, R: int = 256, c: int = 16, k: int = 0) -> list:
    """Per-layer attention work and cache size for each row of Table 2."""
    P = n / rho
    return [
        {"layer": "byte dense", "work": n * n * d, "cache": n * d_kv},
        {"layer": "patch global", "work": P * P * d, "cache": P * d_kv},
        {"layer": "patch local", "work": P * min(w, P) * d, "cache": min(w, P) * d_kv},
        {"layer": "global tiered", "work": P * min(P, R + P / c + k * c) * d,
         "cache": min(P, R + P / c) * d_kv},
    ]


def entry_bytes(config, dtype_bytes: int = 4) -> int:
    """Bytes one cached position takes in one layer."""
    scale = 2                                                    # fp16 scale per quantised vector
    if config.kv_mode == "mla":
        if config.kv_cache_bits == 8:
            return config.mla_latent_dim + config.mla_rope_dim + 2 * scale
        return (config.mla_latent_dim + config.mla_rope_dim) * dtype_bytes
    heads, dim = config.num_key_value_heads, config.head_dim
    if config.kv_cache_bits == 8:
        return 2 * heads * (dim + scale)
    return 2 * heads * dim * dtype_bytes


def kv_cache_bytes(config, length: int, dtype_bytes: int = 4) -> dict:
    """Exact fast and slow cache bytes. ``length``: bytes for a dense model,
    *finished patches* for Bitsformer (the start unit is added here)."""
    per = entry_bytes(config, dtype_bytes)
    if isinstance(config, DenseConfig):
        return {"fast": per * length * config.num_hidden_layers, "slow": 0}
    m = config.latents_per_patch
    units = length + 1
    fast = slow = 0
    for i in range(config.num_hidden_layers):
        if not config.is_global_layer(i):
            fast += per * min(units, config.attention_window) * m
        elif config.memory_mode == "tiered":
            c = config.memory_chunk_size
            chunks = max(0, units - config.memory_recent_patches) // c
            summary = 2 * config.num_key_value_heads * config.head_dim * dtype_bytes
            fast += per * (units - chunks * c) * m + summary * chunks
            slow += per * chunks * c * m if config.memory_top_k else 0
        else:
            fast += per * units * m
    return {"fast": fast, "slow": slow}


def count_parameters(config) -> int:
    """Exact parameter count without allocating memory (meta device)."""
    from ..models.auto import AutoLM

    with torch.device("meta"):
        model = AutoLM.from_config(config)
    return sum(p.numel() for p in model.parameters())


def plan(config, context_bytes: int = 32768, rho: float = 4.0) -> dict:
    """Rough memory figures for a configuration (arithmetic, not a measurement)."""
    params = count_parameters(config)
    length = context_bytes if isinstance(config, DenseConfig) else int(context_bytes / rho)
    cache = kv_cache_bytes(config, length, dtype_bytes=2)
    gib = 1024 ** 3
    return {"parameters": params, "weights_gib_bf16": params * 2 / gib,
            "training_state_gib_min": params * (2 + 4 + 8) / gib,     # weights + grads + AdamW moments
            "kv_cache_gib_bf16": cache["fast"] / gib, "slow_memory_gib": cache["slow"] / gib,
            "context_bytes": context_bytes, "assumed_rho": None if isinstance(config, DenseConfig) else rho}


def training_estimate(config, train_bytes: float = 1e13, rho: float = 4.0, num_gpus: int = 10_000,
                      gpu_peak_flops: float = 989e12, mfu: float = 0.35, gpu_memory_gb: float = 80,
                      usd_per_gpu_hour: float | None = None) -> dict:
    """First-order training budget: 6 * parameters FLOPs per global position (forward + backward).

    Planning arithmetic, not a measurement. It ignores the attention score term of long-context global
    layers, the local modules, communication, failures and repeated experiments, so real cost is higher.
    The default peak is an H100 SXM in BF16."""
    params = count_parameters(config)
    positions = train_bytes if isinstance(config, DenseConfig) else train_bytes / rho
    flops = 6 * params * positions
    gpu_hours = flops / (gpu_peak_flops * mfu) / 3600
    state_bytes = params * (2 + 4 + 8)               # bf16 weights, fp32 gradients, two fp32 AdamW moments
    out = {"parameters": params, "train_bytes": train_bytes, "total_flops": flops, "gpu_hours": gpu_hours,
           "num_gpus": num_gpus, "days": gpu_hours / num_gpus / 24,
           "training_state_tb": state_bytes / 1e12,
           "min_gpus_to_hold_state": int(-(-state_bytes // (gpu_memory_gb * 1e9)))}
    out["state_fits"] = num_gpus >= out["min_gpus_to_hold_state"]
    if params > 20e9:
        out["warning"] = ("models this size need tensor or pipeline parallelism, which Bitsformer does not have; "
                          "read these numbers as the size of the problem, not as a recipe")
    if usd_per_gpu_hour is not None:
        out["usd"] = gpu_hours * usd_per_gpu_hour
    return out


def matched_dense_config(config) -> DenseConfig:
    """The dense byte baseline with about as many parameters as the Bitsformer language model of ``config``
    (paper Table 3, "matched parameters"). Width, depth and heads are kept; the FFN width is adjusted."""
    from ..core.config import default_ffn

    d, layers = config.hidden_size, config.num_hidden_layers
    base = DenseConfig(vocab_size=config.vocab_size, hidden_size=d, num_hidden_layers=layers,
                       num_attention_heads=config.num_attention_heads,
                       num_key_value_heads=config.num_key_value_heads, kv_mode=config.kv_mode,
                       mla_latent_dim=config.mla_latent_dim, mla_rope_dim=config.mla_rope_dim,
                       ffn_hidden_size=default_ffn(d))
    gap = count_parameters(config) - count_parameters(base)
    base.ffn_hidden_size = max(1, base.ffn_hidden_size + round(gap / (3 * d * layers)))
    return base


def size_table() -> list:
    """Exact parameter count of every size (shapes only, no memory used)."""
    from ..core.presets import SIZES, get_config

    rows = []
    for size in SIZES:
        config = get_config(size)
        n = count_parameters(config)
        rows.append({"size": size, "parameters": n, "layers": config.num_hidden_layers,
                     "width": config.hidden_size, "weights_gib_bf16": round(n * 2 / 1024 ** 3, 3)})
    return rows
