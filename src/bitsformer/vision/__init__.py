"""Layer 2. Vision model components."""
from importlib import import_module

_EXPORTS = {
    "BitsformerForImageClassification": "classification",
    "BitsformerForImageSegmentation": "dense",
    "BitsformerForObjectDetection": "dense",
    "BitsformerForVideoClassification": "classification",
    "VisionEncoder": "frontend",
    "box_iou": "dense",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
