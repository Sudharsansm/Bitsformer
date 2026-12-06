"""Layer 3. Generation, decoding, chat and pipelines."""
from importlib import import_module

_EXPORTS = {
    "BANNED": "decoding",
    "ChatCollator": "chat_format",
    "ROLES": "chat_format",
    "SpeculativeStats": "generation",
    "beam_search": "decoding",
    "build": "pipelines",
    "chat": "chat_format",
    "create": "easy",
    "decode_from_source": "generation",
    "encode_chat": "chat_format",
    "generate": "easy",
    "generate_conditional": "generation",
    "generate_ids": "generation",
    "generate_many": "decoding",
    "load": "easy",
    "patches": "easy",
    "penalize": "decoding",
    "pipeline": "easy",
    "process_logits": "generation",
    "sample": "generation",
    "speculative_generate": "generation",
    "stream": "decoding",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
