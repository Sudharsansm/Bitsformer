"""Layer 3. Data, training objectives, optimisation and fine-tuning."""
from importlib import import_module

_EXPORTS = {
    "ByteDataset": "data",
    "ClassificationCollator": "collators",
    "DPOTrainer": "preference",
    "DistillationTrainer": "trainer",
    "EmbeddingCollator": "collators",
    "LoRALinear": "lora",
    "MaskedLMCollator": "collators",
    "MultipleChoiceCollator": "collators",
    "NEW_PARTS": "lora",
    "PreferenceCollator": "collators",
    "QuestionAnsweringCollator": "collators",
    "Seq2SeqCollator": "data",
    "TARGETS": "lora",
    "TaskDataset": "collators",
    "TensorDataset": "collators",
    "TokenClassificationCollator": "collators",
    "Trainer": "trainer",
    "TrainingArguments": "trainer",
    "adapter_state": "lora",
    "answer_log_prob": "preference",
    "apply_lora": "lora",
    "caption_batch": "collators",
    "deduplicate": "data",
    "load_adapter": "lora",
    "load_adapter_weights": "lora",
    "manifest": "data",
    "merge_lora": "lora",
    "pad": "collators",
    "parse_stages": "trainer",
    "read_documents": "data",
    "read_jsonl": "collators",
    "run_info": "runinfo",
    "save_adapter": "lora",
    "save_run_info": "runinfo",
    "set_rope_scaling": "trainer",
    "shape_table": "runinfo",
    "split_documents": "data",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
