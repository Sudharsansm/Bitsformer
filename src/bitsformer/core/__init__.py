"""Layer 1. Configuration, the global backbone and the core Bitsformer body."""
from importlib import import_module

_EXPORTS = {
    "BitsformerConfig": "config",
    "BitsformerModel": "model",
    "ByteTokenizer": "tokenization",
    "CONFIG_NAME": "config",
    "DenseConfig": "config",
    "ENCODERS": "registry",
    "FeedForward": "layers",
    "GlobalLayer": "backbone",
    "GlobalStack": "backbone",
    "HEADS": "registry",
    "LocalBlock": "layers",
    "MoEFeedForward": "moe",
    "ModelOutput": "outputs",
    "PatcherConfig": "config",
    "PreTrainedModel": "base",
    "PretrainedConfig": "config",
    "architecture_report": "report",
    "RMSNorm": "layers",
    "Registry": "registry",
    "SIZES": "presets",
    "SubwordTokenizer": "tokenization",
    "TaskOutput": "outputs",
    "VARIANTS": "presets",
    "WEIGHTS_NAME": "base",
    "default_ffn": "config",
    "get_config": "presets",
    "list_presets": "presets",
    "moe_loss": "moe",
    "next_byte_loss": "outputs",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
