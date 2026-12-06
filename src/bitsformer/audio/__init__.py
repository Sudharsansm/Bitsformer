"""Layer 2. Audio model components."""
from importlib import import_module

_EXPORTS = {
    "AudioEncoder": "frontend",
    "BitsformerForAudioClassification": "classification",
    "BitsformerForTextToSpeech": "speech",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
