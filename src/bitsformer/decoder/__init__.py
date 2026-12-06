"""Layer 1. Output-specific decoders and heads."""
from importlib import import_module

_EXPORTS = {
    "ClassificationHead": "outputs",
    "EmbeddingHead": "outputs",
    "LocalDecoder": "byte",
    "TextHead": "outputs",
    "VectorHead": "outputs",
    "mean_pool": "outputs",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
