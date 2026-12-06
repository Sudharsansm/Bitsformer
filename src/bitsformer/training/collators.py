"""Plain Python records -> training batches, one collator per task.

data = TaskDataset(records, ClassificationCollator(label_names=["neg", "pos"]))
Trainer(model, args, data).train()"""
from __future__ import annotations

import json
import random

import torch

from ..core.tokenization import BOS_ID, EOS_ID, PAD_ID, SEP_ID
from ..encoder.bidirectional import MASK_ID


def read_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f"no records in {path}")
    return rows


def pad(sequences, value=PAD_ID):
    width = max(len(s) for s in sequences)
    return torch.tensor([list(s) + [value] * (width - len(s)) for s in sequences], dtype=torch.long)


def _text(record, max_length):
    ids = list(record["text"].encode())
    if "text_pair" in record:
        ids += [SEP_ID] + list(record["text_pair"].encode())
    if not ids:
        raise ValueError("empty text")
    return ids[:max_length]


def _inputs(rows, prefix=("input_ids", "attention_mask")):
    x = pad(rows)
    return {prefix[0]: x, prefix[1]: pad([[1] * len(r) for r in rows], 0)}


class TaskDataset:
    """records + collator, with the two methods the Trainer needs."""

    def __init__(self, records, collator):
        if not records:
            raise ValueError("no records")
        self.records, self.collator = list(records), collator

    def batch(self, batch_size, generator=None, seq_len=None):
        picks = torch.randint(0, len(self.records), (batch_size,), generator=generator).tolist()
        return self.collator([self.records[i] for i in picks])

    def eval_batches(self, batch_size, max_batches=20, seq_len=None):
        for i in range(0, min(len(self.records), batch_size * max_batches), batch_size):
            yield self.collator(self.records[i:i + batch_size])


class ClassificationCollator:
    """{"text", ["text_pair"], "label"}. label: name, index, list (multi-label) or number (regression)."""

    def __init__(self, label_names=None, problem_type="single_label", max_length=1024):
        self.names, self.kind, self.max_length = label_names, problem_type, max_length

    def _label(self, value):
        index = lambda v: self.names.index(v) if isinstance(v, str) else v
        if self.kind == "multi_label":
            chosen = {index(v) for v in value}
            return [float(i in chosen) for i in range(len(self.names))]
        if self.kind == "regression":
            return value if isinstance(value, list) else float(value)
        return index(value)

    def __call__(self, records):
        batch = _inputs([_text(r, self.max_length) for r in records])
        if "label" in records[0]:
            batch["labels"] = torch.tensor([self._label(r["label"]) for r in records])
        return batch


class TokenClassificationCollator:
    """{"text", "spans": [[start_char, end_char, label_name], ...]}. label_names[0] means "nothing"."""

    def __init__(self, label_names, max_length=1024):
        self.names, self.max_length = list(label_names), max_length

    def byte_labels(self, record):
        text = record["text"]
        offset = [0]
        for ch in text:
            offset.append(offset[-1] + len(ch.encode()))
        labels = [0] * offset[-1]
        for start, end, name in record.get("spans", []):
            if not 0 <= start < end <= len(text):
                raise ValueError(f"span {start}:{end} is outside the text")
            for i in range(offset[start], offset[end]):
                labels[i] = self.names.index(name)
        return labels

    def __call__(self, records):
        batch = _inputs([_text({"text": r["text"]}, self.max_length) for r in records])
        batch["labels"] = pad([self.byte_labels(r)[:self.max_length] for r in records], -100)
        return batch


class QuestionAnsweringCollator:
    """{"question", "context", "answer_start" (character index), "answer"}."""

    def __init__(self, max_length=1024):
        self.max_length = max_length

    def __call__(self, records):
        rows, starts, ends = [], [], []
        for r in records:
            head = list(r["question"].encode()) + [SEP_ID]
            ids = head + list(r["context"].encode())
            at, answer = r["answer_start"], r["answer"]
            if r["context"][at:at + len(answer)] != answer or not answer:
                raise ValueError(f"answer {answer!r} is not at position {at} of the context")
            start = len(head) + len(r["context"][:at].encode())
            end = start + len(answer.encode()) - 1
            if end >= self.max_length:
                raise ValueError("the answer is cut off; raise max_length or split the context")
            rows.append(ids[:self.max_length])
            starts.append(start)
            ends.append(end)
        batch = _inputs(rows)
        batch["start_positions"], batch["end_positions"] = torch.tensor(starts), torch.tensor(ends)
        return batch


class MultipleChoiceCollator:
    """{"question", "choices": [...], "label": index}. Every record needs the same number of choices."""

    def __init__(self, max_length=1024):
        self.max_length = max_length

    def __call__(self, records):
        count = {len(r["choices"]) for r in records}
        if len(count) != 1:
            raise ValueError("records have different numbers of choices")
        C = count.pop()
        rows = [(list(r["question"].encode()) + [SEP_ID] + list(c.encode()))[:self.max_length]
                for r in records for c in r["choices"]]
        batch = _inputs(rows)
        batch = {k: v.reshape(len(records), C, -1) for k, v in batch.items()}
        if "label" in records[0]:
            batch["labels"] = torch.tensor([r["label"] for r in records])
        return batch


class MaskedLMCollator:
    """{"text"} -> hides a fraction of bytes."""

    def __init__(self, probability=0.15, max_length=1024, seed=0):
        self.probability, self.max_length, self.rng = probability, max_length, random.Random(seed)

    def __call__(self, records):
        rows, labels = [], []
        for r in records:
            ids = _text(r, self.max_length)
            hidden = [i for i in range(len(ids)) if self.rng.random() < self.probability] \
                or [self.rng.randrange(len(ids))]
            target = [-100] * len(ids)
            for i in hidden:
                target[i], ids[i] = ids[i], MASK_ID
            rows.append(ids)
            labels.append(target)
        batch = _inputs(rows)
        batch["labels"] = pad(labels, -100)
        return batch


class EmbeddingCollator:
    """{"anchor", "positive"}."""

    def __init__(self, max_length=512):
        self.max_length = max_length

    def __call__(self, records):
        batch = _inputs([list(r["anchor"].encode())[:self.max_length] for r in records])
        batch.update(_inputs([list(r["positive"].encode())[:self.max_length] for r in records],
                             ("positive_ids", "positive_mask")))
        return batch


class PreferenceCollator:
    """{"prompt", "chosen", "rejected"} for DPOTrainer."""

    def __init__(self, max_length=1024):
        self.max_length = max_length

    def __call__(self, records):
        batch = {}
        for key in ("chosen", "rejected"):
            rows, marks = [], []
            for r in records:
                prompt = list(r["prompt"].encode())
                if not prompt:
                    raise ValueError("prompt must not be empty")
                answer = list(r[key].encode()) + [EOS_ID]
                ids = (prompt + answer)[:self.max_length]
                rows.append(ids)
                marks.append(([0] * len(prompt) + [1] * len(answer))[:self.max_length])
            batch[f"{key}_ids"], batch[f"{key}_mask"] = pad(rows), pad(marks, 0)
        return batch


class TensorDataset:
    """Media training: dict of tensors with the same first dimension, e.g.
    {"pixel_values": ..., "labels": ...}."""

    def __init__(self, **tensors):
        sizes = {len(v) for v in tensors.values()}
        if len(sizes) != 1:
            raise ValueError("all tensors need the same number of rows")
        self.tensors, self.n = tensors, sizes.pop()

    def batch(self, batch_size, generator=None, seq_len=None):
        picks = torch.randint(0, self.n, (batch_size,), generator=generator)
        return {k: v[picks] for k, v in self.tensors.items()}

    def eval_batches(self, batch_size, max_batches=20, seq_len=None):
        for i in range(0, min(self.n, batch_size * max_batches), batch_size):
            yield {k: v[i:i + batch_size] for k, v in self.tensors.items()}


def caption_batch(texts, prompts=None):
    """Targets for media-to-text: returns decoder_input_ids and labels."""
    prompts = prompts or [""] * len(texts)
    inputs, labels = [], []
    for prompt, text in zip(prompts, texts):
        question = list(prompt.encode()) + [SEP_ID] if prompt else []
        answer = list(text.encode())
        inputs.append([BOS_ID] + question + answer + [PAD_ID])
        # only the answer (and its EOS) is scored, not the question
        labels.append([BOS_ID] + [-100] * len(question) + answer + [EOS_ID])
    return {"decoder_input_ids": pad(inputs), "labels": pad(labels, -100)}
