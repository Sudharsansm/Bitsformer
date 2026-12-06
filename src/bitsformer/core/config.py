"""Settings of every model, saved as config.json."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields


CONFIG_NAME = "config.json"


@dataclass
class PretrainedConfig:
    model_type = "base"

    def to_dict(self) -> dict:
        return {"model_type": self.model_type, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict, **overrides):
        data = {**data, **overrides}
        data.pop("model_type", None)
        data.pop("architecture", None)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown settings for {cls.__name__}: {sorted(unknown)}")
        return cls(**data)

    def save_pretrained(self, folder: str, architecture: str | None = None) -> None:
        os.makedirs(folder, exist_ok=True)
        data = self.to_dict()
        if architecture:
            data["architecture"] = architecture
        with open(os.path.join(folder, CONFIG_NAME), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def replace(self, **changes):
        """A checked copy with some settings changed."""
        return type(self).from_dict(self.to_dict(), **changes)

    @classmethod
    def from_pretrained(cls, folder: str, **overrides):
        path = folder if folder.endswith(".json") else os.path.join(folder, CONFIG_NAME)
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f), **overrides)


@dataclass
class PatcherConfig(PretrainedConfig):
    """The small causal byte language model q_phi (paper 3.2)."""

    model_type = "bitsformer_patcher"
    vocab_size: int = 260
    hidden_size: int = 128
    num_layers: int = 2
    num_heads: int = 4
    window: int = 64          # bytes each position can look back (keeps cost linear)
    rope_theta: float = 10000.0
    initializer_range: float = 0.02

    def __post_init__(self):
        _check_heads(self.hidden_size, self.num_heads, "patcher")


@dataclass
class BitsformerConfig(PretrainedConfig):
    """All settings of a Bitsformer model. Defaults are the paper's Tiny row (Table 1)."""

    model_type = "bitsformer"
    vocab_size: int = 260                 # 256 bytes + PAD, BOS, EOS, SEP

    # global latent model (3.4)
    hidden_size: int = 384                # d
    num_hidden_layers: int = 8            # N
    num_attention_heads: int = 6          # n_h
    num_key_value_heads: int = 2          # n_kv
    attention_window: int = 128           # w, in patches
    global_every: int = 4                 # G
    ffn_hidden_size: int | None = None    # default: about 8/3 * d
    rope_theta: float = 10000.0
    rope_scaling: float = 1.0             # >1 stretches positions for longer contexts (5.2)

    # local byte encoder / decoder (3.3, 3.5)
    local_hidden_size: int = 256          # d_loc
    local_encoder_layers: int = 2
    local_decoder_layers: int = 2
    local_num_heads: int = 4
    encoder_left_context: int = 8         # bytes before the patch the encoder may see
    decoder_window: int = 64              # causal byte window of the local decoder
    latents_per_patch: int = 1            # m
    ngram_buckets: int = 0                # >0 adds hashed byte 2/3-gram embeddings (A10)
    multi_byte_heads: int = 0             # extra heads predicting bytes t+2.. (3.8)

    # patcher (3.2)
    patcher_type: str = "entropy"         # entropy | surprisal | fixed
    entropy_threshold: float = 2.0        # tau, in nats; calibrate on your data
    min_patch_len: int = 1
    max_patch_len: int = 16
    fixed_patch_len: int = 4
    force_boundary_bytes: tuple = (258,)  # a patch always ends after these (EOS)
    freeze_patcher: bool = True
    patcher_hidden_size: int = 128
    patcher_layers: int = 2
    patcher_heads: int = 4
    patcher_window: int = 64

    # key-value cache (3.4, 3.6, 3.8)
    kv_mode: str = "gqa"                  # mha | gqa | mla
    mla_latent_dim: int = 64              # d_c
    mla_rope_dim: int = 16                # positional part of each MLA entry
    kv_cache_bits: int = 16               # 16 (keep dtype) | 8
    memory_mode: str = "none"             # none | tiered
    memory_recent_patches: int = 256      # R (tier 1)
    memory_chunk_size: int = 16           # c (tier 2)
    memory_top_k: int = 0                 # k exact chunks fetched back (tier 3)

    # encoder-decoder (3.7)
    is_encoder_decoder: bool = False
    source_layers: int | None = None      # default: same as num_hidden_layers

    # task heads
    num_labels: int = 2
    problem_type: str = "single_label"    # single_label | multi_label | regression
    label_names: list | None = None
    byte_layers: int = 2                  # bidirectional byte layers of the encoder models

    # mixture of experts in the global feed-forward layers (0 = off)
    num_experts: int = 0
    experts_per_token: int = 2
    moe_aux_weight: float = 0.01          # load-balancing loss
    weight_bits: int = 16                 # 8 after quantize_weights()

    # vision-language, speech output, series, decision models
    vision_stem: str = "linear"           # linear | conv
    max_images: int = 4
    frames_per_byte: int = 2              # text-to-speech
    series_channels: int = 1
    series_patch: int = 8
    horizon: int = 16
    state_dim: int = 4

    # composed models (build_model)
    modalities: list | None = None
    output_type: str | None = None
    fusion_layers: int = 2

    # image / video / audio front ends (experimental, beyond the paper)
    image_size: int = 32                  # largest image side
    image_patch_size: int = 8
    num_channels: int = 3
    max_frames: int = 16                  # video
    audio_frame_size: int = 320           # samples per audio position

    initializer_range: float = 0.02
    dropout: float = 0.0

    def __post_init__(self):
        self.force_boundary_bytes = tuple(int(b) for b in self.force_boundary_bytes)
        if self.kv_mode == "mha":
            self.num_key_value_heads = self.num_attention_heads
        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = default_ffn(self.hidden_size)
        _check_heads(self.hidden_size, self.num_attention_heads, "global")
        _check_heads(self.local_hidden_size, self.local_num_heads, "local")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.hidden_size % self.local_num_heads:
            raise ValueError("hidden_size must be divisible by local_num_heads")
        _one_of("patcher_type", self.patcher_type, ("entropy", "surprisal", "fixed"))
        _one_of("kv_mode", self.kv_mode, ("mha", "gqa", "mla"))
        _one_of("memory_mode", self.memory_mode, ("none", "tiered"))
        _one_of("kv_cache_bits", self.kv_cache_bits, (8, 16))
        _one_of("weight_bits", self.weight_bits, (8, 16))
        _one_of("vision_stem", self.vision_stem, ("linear", "conv"))
        if self.num_experts and not 1 <= self.experts_per_token <= self.num_experts:
            raise ValueError("need 1 <= experts_per_token <= num_experts")
        _one_of("problem_type", self.problem_type, ("single_label", "multi_label", "regression"))
        if self.label_names is not None:
            self.num_labels = len(self.label_names)
        if self.image_size % self.image_patch_size:
            raise ValueError("image_size must be a multiple of image_patch_size")
        if not 1 <= self.min_patch_len <= self.max_patch_len:
            raise ValueError("need 1 <= min_patch_len <= max_patch_len")
        if self.patcher_type == "fixed" and self.fixed_patch_len < 1:
            raise ValueError("fixed_patch_len must be >= 1")
        if min(self.attention_window, self.global_every, self.latents_per_patch, self.decoder_window) < 1:
            raise ValueError("attention_window, global_every, latents_per_patch, decoder_window must be >= 1")
        if self.memory_mode == "tiered":
            if self.kv_mode == "mla" or self.kv_cache_bits == 8:
                raise ValueError("tiered memory does not combine with MLA or the 8-bit cache")
            if self.memory_recent_patches < 1 or self.memory_chunk_size < 2 or self.memory_top_k < 0:
                raise ValueError("invalid tiered memory settings")

    # derived values -----------------------------------------------------
    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def encoder_band(self) -> int:
        longest = self.fixed_patch_len if self.patcher_type == "fixed" else self.max_patch_len
        return longest + self.encoder_left_context

    @property
    def longest_patch(self) -> int:
        return self.fixed_patch_len if self.patcher_type == "fixed" else self.max_patch_len

    def is_global_layer(self, index: int, num_layers: int | None = None) -> bool:
        n = num_layers or self.num_hidden_layers
        return (index + 1) % self.global_every == 0 or index == n - 1

    def patcher_config(self) -> PatcherConfig:
        return PatcherConfig(vocab_size=self.vocab_size, hidden_size=self.patcher_hidden_size,
                             num_layers=self.patcher_layers, num_heads=self.patcher_heads,
                             window=self.patcher_window)


@dataclass
class DenseConfig(PretrainedConfig):
    """Ordinary dense-attention model (baseline A0). With another vocab_size it is the subword baseline."""

    model_type = "bitsformer_dense"
    vocab_size: int = 260
    hidden_size: int = 384
    num_hidden_layers: int = 8
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    ffn_hidden_size: int | None = None
    rope_theta: float = 10000.0
    rope_scaling: float = 1.0
    kv_mode: str = "gqa"
    mla_latent_dim: int = 64
    mla_rope_dim: int = 16
    kv_cache_bits: int = 16
    num_experts: int = 0
    experts_per_token: int = 2
    moe_aux_weight: float = 0.01
    weight_bits: int = 16
    initializer_range: float = 0.02
    dropout: float = 0.0

    def __post_init__(self):
        if self.kv_mode == "mha":
            self.num_key_value_heads = self.num_attention_heads
        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = default_ffn(self.hidden_size)
        _check_heads(self.hidden_size, self.num_attention_heads, "dense")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


def default_ffn(d: int) -> int:
    return max(64, 64 * round(d * 8 / 3 / 64))


def _check_heads(width: int, heads: int, name: str) -> None:
    if width % heads or (width // heads) % 2:
        raise ValueError(f"{name}: width {width} / heads {heads} must give an even head size (RoPE)")


def _one_of(name, value, allowed):
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
