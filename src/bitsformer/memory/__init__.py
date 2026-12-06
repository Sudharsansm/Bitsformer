"""Layer 1. KV caches and hierarchical context memory."""
from importlib import import_module

_EXPORTS = {
    "BitsformerCache": "cache",
    "Compressor": "compressor",
    "LayerCache": "cache",
    "Store": "cache",
    "TieredMemoryMixin": "tiered",
    "dequantize_int8": "cache",
    "quantize_int8": "cache",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
