"""Named configurations. Sizes tiny..xxxl follow Table 1 of the paper; ``nano`` is a debug size and
``1t``, ``5t`` and
``10t`` (about 1, 5 and 10 trillion parameters) are untrained, unvalidated extrapolations.

Name = size[-variant], e.g. "tiny", "small-mla", "tiny-global", "dense-tiny".
Where Table 1 gives a range, one value was chosen (base: N=28, d=1536, G=5, 5 local layers)."""
from __future__ import annotations

from .config import BitsformerConfig, DenseConfig


_COLUMNS = ("num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads",
            "attention_window", "global_every", "local_layers", "local_hidden_size")


SIZES = {
    "nano":  (4, 128, 4, 2, 16, 2, 1, 64),
    "tiny":  (8, 384, 6, 2, 128, 4, 2, 256),
    "small": (16, 768, 12, 4, 256, 4, 4, 384),
    "base":  (28, 1536, 24, 6, 512, 5, 5, 512),
    "large": (40, 3072, 24, 8, 1024, 6, 6, 768),
    "xl":    (48, 4096, 32, 8, 1024, 6, 7, 1024),
    "xxl":   (64, 6144, 48, 8, 2048, 8, 8, 1280),
    "xxxl":  (80, 8192, 64, 8, 2048, 8, 8, 1536),
    # not rows of Table 1: extrapolations past "XXXL and above", for counting and planning only
    "1t":    (192, 22528, 176, 16, 4096, 8, 8, 2048),
    "5t":    (240, 45056, 352, 16, 4096, 8, 8, 3072),
    "10t":   (288, 58368, 456, 24, 4096, 8, 8, 4096),
}


VARIANTS = {
    "mha": {"kv_mode": "mha"},
    "mla": {"kv_mode": "mla"},
    "int8": {"kv_cache_bits": 8},
    "tiered": {"memory_mode": "tiered"},
    "tiered3": {"memory_mode": "tiered", "memory_top_k": 2},
    "fixed": {"patcher_type": "fixed"},
    "surprisal": {"patcher_type": "surprisal", "entropy_threshold": 4.0},
    "global": {"global_every": 1},
    "ngram": {"ngram_buckets": 4096},
}


def _settings(size: str) -> dict:
    row = dict(zip(_COLUMNS, SIZES[size]))
    layers = row.pop("local_layers")
    row.update(local_encoder_layers=layers, local_decoder_layers=layers,
               local_num_heads=max(4, row["local_hidden_size"] // 64) if size != "nano" else 4)
    while row["hidden_size"] % row["local_num_heads"] or row["local_hidden_size"] % row["local_num_heads"] \
            or (row["local_hidden_size"] // row["local_num_heads"]) % 2:
        row["local_num_heads"] //= 2
    if size == "nano":
        row.update(patcher_hidden_size=64, patcher_layers=1, patcher_window=32, max_patch_len=8,
                   decoder_window=32, memory_recent_patches=32, memory_chunk_size=8,
                   mla_latent_dim=32, mla_rope_dim=8)
    return row


def get_config(name: str, **overrides):
    """``name``: "tiny", "bitsformer-tiny-mla", "dense-small", ..."""
    parts = name.lower().split("-")
    if parts and parts[0] == "bitsformer":
        parts = parts[1:]
    dense = bool(parts) and parts[0] == "dense"
    if dense:
        parts = parts[1:]
    if not parts or parts[0] not in SIZES:
        raise ValueError(f"Unknown preset {name!r}. Sizes: {list(SIZES)}; variants: {list(VARIANTS)}")
    size, variants = parts[0], parts[1:]
    settings = _settings(size)
    for v in variants:
        if v not in VARIANTS or (dense and v not in ("mha", "mla", "int8")):
            raise ValueError(f"Unknown variant {v!r} in preset {name!r}")
        settings.update(VARIANTS[v])
    if dense:
        keep = ("num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads",
                "kv_mode", "kv_cache_bits", "mla_latent_dim", "mla_rope_dim")
        settings = {k: v for k, v in settings.items() if k in keep}
        return DenseConfig(**{**settings, **overrides})
    return BitsformerConfig(**{**settings, **overrides})


def list_presets() -> list:
    names = [f"bitsformer-{s}" for s in SIZES]
    names += [f"bitsformer-{s}-{v}" for s in SIZES for v in VARIANTS]
    return names + [f"dense-{s}" for s in SIZES]
