"""Layer 3. Quantisation, export, conversion and serving."""
from importlib import import_module

_EXPORTS = {
    "DTYPES": "conversion",
    "Int8Linear": "quantization",
    "MAX_BODY": "server",
    "MAX_NEW_BYTES": "server",
    "TEXT_TASKS": "server",
    "WEIGHTS": "conversion",
    "convert_precision": "conversion",
    "export_model": "exporting",
    "from_pytorch": "conversion",
    "make_server": "server",
    "model_nbytes": "quantization",
    "quantize_weights": "quantization",
    "replace_linears": "quantization",
    "serve": "server",
    "to_pytorch": "conversion",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
