"""Four short calls: create, load, generate, patches. Plus a ``pipeline``."""
from __future__ import annotations

import torch

from ..core.presets import get_config
from ..core.tokenization import ByteTokenizer
from .generation import generate_ids
from ..models.auto import AutoForTask, AutoLM, TASKS
from ..models.dense import DenseLM
from ..patch.boundaries import patch_strings


_tokenizer = ByteTokenizer()


MAX_REAL_PARAMETERS = 3_000_000_000      # above this, create() refuses unless allow_huge=True


def create(name: str = "tiny", device=None, dtype=None, allow_huge: bool = False, **overrides):
    """A new (untrained) model.

    ``device="meta"`` builds shapes only (no memory), so any size can be counted. A model above 3 billion
    parameters is not allocated for real unless ``allow_huge=True``."""
    config = get_config(name, **overrides)
    target = None if device is None else torch.device(device)
    if not allow_huge and (target is None or target.type != "meta"):
        with torch.device("meta"):
            count = sum(p.numel() for p in AutoLM.from_config(config).parameters())
        if count > MAX_REAL_PARAMETERS:
            raise MemoryError(f"{name!r} has {count / 1e9:,.1f} billion parameters, too large to allocate here. "
                              'Use device="meta" to inspect it, bf.training_estimate to plan, or allow_huge=True.')
    if target is None:
        model = AutoLM.from_config(config)
    else:
        with target:
            model = AutoLM.from_config(config)
    return (model if dtype is None else model.to(dtype)).eval()


def load(folder: str, device: str = "cpu", **overrides):
    """``overrides`` change saved settings, e.g. memory_mode="tiered" for training stage 3."""
    return AutoLM.from_pretrained(folder, device=device, **overrides)


def generate(model, prompt: str, max_new_bytes: int = 64, **kwargs) -> str:
    """Returns prompt + continuation as text."""
    ids = torch.tensor([_tokenizer.encode(prompt)], device=model.device)
    if ids.shape[1] == 0:
        raise ValueError("prompt must not be empty")
    return _tokenizer.decode(generate_ids(model, ids, max_new_bytes=max_new_bytes, **kwargs)[0])


@torch.no_grad()
def patches(model, text: str) -> list:
    """How the model cuts ``text``: a list of byte strings that join back to the input."""
    body = getattr(model, "model", model)
    if isinstance(model, DenseLM) or not hasattr(body, "patcher"):
        raise TypeError("only Bitsformer models cut text into patches")
    data = text.encode("utf-8")
    if not data:
        return []
    body.eval()
    starts, _ = body.boundaries(torch.tensor([list(data)], device=body.device))
    return patch_strings(data, starts[0].tolist())


def pipeline(task: str = "text-generation", model="nano", device: str = "cpu"):
    """One callable per task. ``model``: a saved folder, a model object, or (untrained) a preset name.

    text-generation, text2text-generation / translation / summarization, patching, text-classification,
    token-classification, question-answering, multiple-choice, fill-mask, feature-extraction,
    sentence-similarity, image-classification, video-classification, audio-classification,
    image-to-text, video-to-text, automatic-speech-recognition
    """
    import os

    from .pipelines import build

    names = {"text-generation": "causal-lm", "patching": "causal-lm", "text2text-generation": "seq2seq-lm",
             "translation": "seq2seq-lm", "summarization": "seq2seq-lm",
             "text-classification": "sequence-classification", "fill-mask": "masked-lm",
             "feature-extraction": "sentence-embedding", "sentence-similarity": "sentence-embedding",
             "automatic-speech-recognition": "speech-to-text", "chat": "causal-lm"}
    kind = names.get(task, task)
    if kind not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    if isinstance(model, str):
        if os.path.isdir(model):
            model = load(model, device)
        else:
            extra = {"is_encoder_decoder": True} if kind == "seq2seq-lm" else {}
            model = AutoForTask.from_config(kind, get_config(model, **extra)).to(device).eval()
    return build(task, model)
