"""Layer 2. Cross-modal models."""
from importlib import import_module

_EXPORTS = {
    "BitsformerForImageToText": "media_text",
    "BitsformerForSpeechToText": "media_text",
    "BitsformerForVideoToText": "media_text",
    "BitsformerForVisionChat": "vision_chat",
    "ByteMediaCollator": "byte_media",
    "audio_to_bytes": "byte_media",
    "bytes_to_audio": "byte_media",
    "generate_bytes": "byte_media",
    "generate_image": "byte_media",
    "image_to_bytes": "byte_media",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
