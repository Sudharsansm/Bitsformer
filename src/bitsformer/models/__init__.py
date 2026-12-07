"""Layer 2. Ready-to-use model architectures."""
from importlib import import_module

_EXPORTS = {
    "AutoConfig": "auto",
    "AutoForTask": "auto",
    "AutoLM": "auto",
    "AutoModel": "auto",
    "BitsformerForConditionalGeneration": "seq2seq",
    "BitsformerForDecision": "structured",
    "BitsformerForMaskedLM": "text",
    "BitsformerForMultipleChoice": "text",
    "BitsformerForQuestionAnswering": "text",
    "BitsformerForSentenceEmbedding": "text",
    "BitsformerForSequenceClassification": "text",
    "BitsformerForTabular": "structured",
    "BitsformerForTimeSeriesForecasting": "structured",
    "BitsformerForTokenClassification": "text",
    "BitsformerLM": "language",
    "ComposedModel": "composed",
    "DenseLM": "dense",
    "DenseModel": "dense",
    "TASKS": "auto",
    "build_model": "composed",
    "register_model": "auto",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
