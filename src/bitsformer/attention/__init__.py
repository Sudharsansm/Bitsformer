"""Layer 1. Local, global, causal and cross-attention."""
from importlib import import_module

_EXPORTS = {
    "CrossAttention": "modules",
    "GlobalAttention": "global_attention",
    "SimpleAttention": "modules",
    "WindowBlock": "window",
    "apply_rope": "functional",
    "banded_attention": "functional",
    "repeat_kv": "functional",
    "sdpa": "functional",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
