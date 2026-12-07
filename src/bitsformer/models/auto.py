"""Load the right class from a saved folder; register your own model types."""
from __future__ import annotations

import json
import os

from ..audio.classification import BitsformerForAudioClassification
from ..audio.speech import BitsformerForTextToSpeech
from .composed import ComposedModel
from ..core.config import BitsformerConfig, DenseConfig, PatcherConfig
from ..core.model import BitsformerModel
from ..encoder.bidirectional import BitsformerEncoderModel
from .dense import DenseLM, DenseModel
from .language import BitsformerLM
from .seq2seq import BitsformerForConditionalGeneration
from .structured import BitsformerForDecision, BitsformerForTabular, BitsformerForTimeSeriesForecasting
from .text import BitsformerForMaskedLM, BitsformerForMultipleChoice, BitsformerForQuestionAnswering, BitsformerForSentenceEmbedding, BitsformerForSequenceClassification, BitsformerForTokenClassification
from ..multimodal.media_text import BitsformerForImageToText, BitsformerForSpeechToText, BitsformerForVideoToText
from ..multimodal.vision_chat import BitsformerForVisionChat
from ..patch.patcher import Patcher
from ..vision.classification import BitsformerForImageClassification, BitsformerForVideoClassification
from ..vision.dense import BitsformerForImageSegmentation, BitsformerForObjectDetection


_CONFIGS = {c.model_type: c for c in (BitsformerConfig, DenseConfig, PatcherConfig)}


TASKS = {
    "causal-lm": BitsformerLM,
    "seq2seq-lm": BitsformerForConditionalGeneration,
    "masked-lm": BitsformerForMaskedLM,
    "sequence-classification": BitsformerForSequenceClassification,
    "token-classification": BitsformerForTokenClassification,
    "question-answering": BitsformerForQuestionAnswering,
    "multiple-choice": BitsformerForMultipleChoice,
    "sentence-embedding": BitsformerForSentenceEmbedding,
    "encoder": BitsformerEncoderModel,
    "image-classification": BitsformerForImageClassification,
    "video-classification": BitsformerForVideoClassification,
    "audio-classification": BitsformerForAudioClassification,
    "image-to-text": BitsformerForImageToText,
    "video-to-text": BitsformerForVideoToText,
    "speech-to-text": BitsformerForSpeechToText,
    "vision-chat": BitsformerForVisionChat,
    "image-segmentation": BitsformerForImageSegmentation,
    "object-detection": BitsformerForObjectDetection,
    "text-to-speech": BitsformerForTextToSpeech,
    "time-series-forecasting": BitsformerForTimeSeriesForecasting,
    "tabular": BitsformerForTabular,
    "decision": BitsformerForDecision,
    "composed": ComposedModel,
}


_CLASSES = {c.__name__: c for c in (*TASKS.values(), BitsformerModel, DenseModel, DenseLM, Patcher)}


def register_model(cls, task: str | None = None):
    """Make your own model class loadable with AutoLM / AutoForTask. Usable as a decorator."""
    existing = _CLASSES.get(cls.__name__)
    if existing is not None and existing is not cls:
        raise ValueError(f"a model called {cls.__name__} is already registered")
    _CLASSES[cls.__name__] = cls
    _CONFIGS[cls.config_class.model_type] = cls.config_class
    if task:
        TASKS[task] = cls
    return cls


def _read(folder):
    path = os.path.join(folder, "config.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No saved model folder at {folder!r} (nothing is downloaded)")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class AutoConfig:
    @staticmethod
    def from_pretrained(folder, **overrides):
        kind = _read(folder).get("model_type")
        if kind not in _CONFIGS:
            raise ValueError(f"Unknown model_type {kind!r}")
        return _CONFIGS[kind].from_pretrained(folder, **overrides)


class AutoLM:
    """Loads whatever class was saved; ``from_config`` builds a language model."""

    @staticmethod
    def class_for(config):
        if isinstance(config, PatcherConfig):
            return Patcher
        if isinstance(config, DenseConfig):
            return DenseLM
        return BitsformerForConditionalGeneration if config.is_encoder_decoder else BitsformerLM

    @classmethod
    def from_config(cls, config):
        return cls.class_for(config)(config)

    @classmethod
    def from_pretrained(cls, folder, device="cpu", **overrides):
        config = AutoConfig.from_pretrained(folder)
        name = _read(folder).get("architecture")
        if name and name not in _CLASSES:
            raise ValueError(f"{name} is not registered; import it and call register_model first")
        kind = _CLASSES[name] if name else cls.class_for(config)
        return kind.from_pretrained(folder, device=device, **overrides)


class AutoForTask:
    """AutoForTask.from_config("token-classification", config) or .from_pretrained(task, folder)."""

    @staticmethod
    def class_for(task):
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}; choose from {sorted(TASKS)}")
        return TASKS[task]

    @classmethod
    def from_config(cls, task, config):
        return cls.class_for(task)(config)

    @classmethod
    def from_pretrained(cls, task, folder, device="cpu", **overrides):
        want = cls.class_for(task)
        saved = _read(folder).get("architecture")
        if saved != want.__name__:
            raise ValueError(f"{folder} holds a {saved}, not a {want.__name__}. "
                             "To fine-tune from a language model use model.load_backbone(folder).")
        return want.from_pretrained(folder, device=device, **overrides)


class AutoModel:
    """The body only (no output layer). Also loads a body out of an LM folder."""

    @staticmethod
    def from_pretrained(folder, device="cpu"):
        model = AutoLM.from_pretrained(folder, device=device)
        for name in ("bitsformer", "model"):
            if hasattr(model, name):
                return getattr(model, name)
        return model

    @staticmethod
    def from_config(config):
        return (DenseModel if isinstance(config, DenseConfig) else BitsformerModel)(config)


def _auto_for(name: str, task: str):
    """An ``AutoModelFor...`` class: ``.from_config(config)`` and ``.from_pretrained(folder, device)``."""
    def from_config(config):
        return AutoForTask.from_config(task, config)

    def from_pretrained(folder, device="cpu", **overrides):
        return AutoForTask.from_pretrained(task, folder, device=device, **overrides)

    return type(name, (), {"__doc__": f"Loads the {task!r} model.", "task": task,
                           "from_config": staticmethod(from_config),
                           "from_pretrained": staticmethod(from_pretrained)})


# the Transformers names
AutoModelForCausalLM = AutoLM
AutoModelForSequenceClassification = _auto_for("AutoModelForSequenceClassification", "sequence-classification")
AutoModelForTokenClassification = _auto_for("AutoModelForTokenClassification", "token-classification")
AutoModelForQuestionAnswering = _auto_for("AutoModelForQuestionAnswering", "question-answering")
AutoModelForMultipleChoice = _auto_for("AutoModelForMultipleChoice", "multiple-choice")
AutoModelForMaskedLM = _auto_for("AutoModelForMaskedLM", "masked-lm")
AutoModelForSeq2SeqLM = _auto_for("AutoModelForSeq2SeqLM", "seq2seq-lm")
AutoModelForImageClassification = _auto_for("AutoModelForImageClassification", "image-classification")
AutoModelForVideoClassification = _auto_for("AutoModelForVideoClassification", "video-classification")
AutoModelForAudioClassification = _auto_for("AutoModelForAudioClassification", "audio-classification")
AutoModelForImageSegmentation = _auto_for("AutoModelForImageSegmentation", "image-segmentation")
AutoModelForObjectDetection = _auto_for("AutoModelForObjectDetection", "object-detection")
AutoModelForImageTextToText = _auto_for("AutoModelForImageTextToText", "image-to-text")
AutoModelForVisionChat = _auto_for("AutoModelForVisionChat", "vision-chat")
AutoModelForSpeechSeq2Seq = _auto_for("AutoModelForSpeechSeq2Seq", "speech-to-text")
AutoModelForTextToWaveform = _auto_for("AutoModelForTextToWaveform", "text-to-speech")
AutoModelForTimeSeriesForecasting = _auto_for("AutoModelForTimeSeriesForecasting", "time-series-forecasting")
AutoModelForTabular = _auto_for("AutoModelForTabular", "tabular")
AutoModelForSentenceEmbedding = _auto_for("AutoModelForSentenceEmbedding", "sentence-embedding")
