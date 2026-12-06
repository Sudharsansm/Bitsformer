"""Layer 1. Input-specific encoders."""
from importlib import import_module

_EXPORTS = {
    "BitsformerEncoderModel": "bidirectional",
    "BitsformerSourceEncoder": "source",
    "LocalEncoder": "byte",
    "MASK_ID": "bidirectional",
    "MediaEncoder": "media",
    "SeriesInput": "inputs",
    "SignalInput": "inputs",
    "TableInput": "inputs",
    "TextInput": "inputs",
    "media_encoder": "media",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
