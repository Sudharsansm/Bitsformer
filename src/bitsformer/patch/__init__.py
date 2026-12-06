"""Layer 1. Adaptive byte patching."""
from importlib import import_module

_EXPORTS = {
    "Patcher": "patcher",
    "calibrate_threshold": "boundaries",
    "decide_boundaries": "boundaries",
    "entropy_and_surprisal": "boundaries",
    "patch_strings": "boundaries",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
