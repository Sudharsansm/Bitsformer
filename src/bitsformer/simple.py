"""Bitsformer in easy words.

    import bitsformer as bf

    ai = bf.Bitsformer("classify")
    ai.learn([("I love it", "good"), ("I hate it", "bad")])
    ai.ask("love it")          # -> "good"
    ai.save("my_ai")
    ai = bf.Bitsformer.load("my_ai")

Every task uses the same words: learn, ask, test, save, load. ``ai.model`` is the ordinary model
underneath, for everything the simple words do not cover."""
from __future__ import annotations

import csv
import json
import math
import os
import tempfile

import torch

from .core.devices import pick_device
from .core.model import BitsformerModel
from .core.presets import get_config
from .core.tokenization import BOS_ID
from .inference.pipelines import build as build_pipeline
from .models.auto import AutoForTask, AutoLM
from .patch.boundaries import calibrate_threshold
from .patch.patcher import Patcher
from .training.collators import (ClassificationCollator, EmbeddingCollator, QuestionAnsweringCollator, TaskDataset,
                                 TensorDataset, caption_batch)
from .training.data import ByteDataset, Seq2SeqCollator, read_documents
from .training.trainer import Trainer, TrainingArguments


SETTINGS_FILE = "easy.json"

# word -> (model type, steps, what learn() takes, what ask() takes -> gives)
TASKS = {
    "write":     ("causal-lm", 600, "list of texts, or a text file / folder", 'start of a text -> longer text'),
    "chat":      ("causal-lm", 600, "list of (question, answer)", "question -> answer"),
    "translate": ("seq2seq-lm", 2500, "list of (input text, output text)", "text -> text"),
    "classify":  ("sequence-classification", 300, "list of (text, label)", "text -> label"),
    "answer":    ("question-answering", 600, "list of (question, passage, answer)", "question, passage -> answer"),
    "similar":   ("sentence-embedding", 300, "list of (text, text with the same meaning)", "text, text -> score"),
    "image":     ("image-classification", 400, "(images N,C,H,W , labels)", "one image -> label"),
    "audio":     ("audio-classification", 400, "(waveforms N,samples , labels)", "one waveform -> label"),
    "caption":   ("image-to-text", 800, "(images N,C,H,W , texts)", "one image -> text"),
    "forecast":  ("time-series-forecasting", 600, "list of numbers, or a list of such lists", "recent numbers -> next numbers"),
    "table":     ("tabular", 500, "(rows of numbers , labels)", "one row -> label"),
}
_BYTE_TASKS = ("write", "chat", "translate", "classify", "answer", "similar")


def tasks() -> None:
    """Print every task with its data and its question/answer form."""
    for name, (_, _, learn, ask) in TASKS.items():
        print(f"{name:10s} learn: {learn:45s} ask: {ask}")


def _rows(data, width: int, task: str) -> list:
    """A list of tuples, or a .csv file with one header line."""
    if isinstance(data, str):
        if not data.endswith(".csv"):
            raise ValueError(f"{task}: give a list or a .csv file")
        with open(data, newline="", encoding="utf-8") as f:
            data = [tuple(r) for r in list(csv.reader(f))[1:] if r]
    rows = list(data)
    if not rows or any(isinstance(r, str) or len(r) != width for r in rows):
        raise ValueError(f"{task} needs {TASKS[task][2]}")
    return rows


def _pair(data, task: str):
    if not isinstance(data, (tuple, list)) or len(data) != 2:
        raise ValueError(f"{task} needs {TASKS[task][2]}")
    inputs, targets = data
    if len(inputs) != len(targets) or not len(targets):
        raise ValueError(f"{task}: {len(inputs)} inputs but {len(targets)} answers")
    return inputs, list(targets)


class Bitsformer:
    """task: one of ``bitsformer.simple.TASKS``. size: "nano" runs on a laptop CPU.
    patches: "adaptive" (the paper: a patcher is trained first) or "fixed".
    device: "auto", "cpu", "gpu", "cuda", "xpu", "mps" or "tpu". Other settings go to the model."""

    def __init__(self, task: str = "write", size: str = "nano", patches: str = "adaptive", device: str = "auto",
                 **settings):
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}; choose one of: {', '.join(TASKS)}")
        if patches not in ("adaptive", "fixed"):
            raise ValueError('patches must be "adaptive" or "fixed"')
        get_config(size)                                   # fail early on a wrong size
        self.task, self.size, self.patches, self.settings = task, size, patches, dict(settings)
        self.model, self.info = None, {}
        self.device = pick_device(device)

    def __repr__(self):
        state = "not trained" if self.model is None else f"{self.model.num_parameters():,} parameters"
        return f"Bitsformer(task={self.task!r}, size={self.size!r}, {state})"

    # learn ------------------------------------------------------------------
    def learn(self, data, steps: int | None = None, batch_size: int = 16, speed: float | None = None,
              quiet: bool = False, seed: int = 0, precision: str = "fp32", callbacks=None):
        """Train on ``data`` (see ``tasks()``). Call again to keep learning. ``speed`` is the learning rate."""
        torch.manual_seed(seed)
        steps = steps or TASKS[self.task][1]
        speed = speed or (1e-3 if self.size == "nano" else 3e-4)
        first = self.model is None
        dataset, texts, config = self._prepare(data, first)
        if first:
            kind = TASKS[self.task][0]
            settings = {**config, **self.settings}
            if self.task in _BYTE_TASKS and self.patches == "fixed":
                settings = {"patcher_type": "fixed", "fixed_patch_len": 2, **settings}
            model_config = get_config(self.size, **settings)
            self.model = (AutoLM.from_config(model_config) if kind == "causal-lm"
                          else AutoForTask.from_config(kind, model_config))
        with tempfile.TemporaryDirectory() as scratch:
            args = TrainingArguments(output_dir=scratch, max_steps=steps, batch_size=batch_size, seq_len=128,
                                     learning_rate=speed, warmup_steps=max(1, steps // 10),
                                     logging_steps=max(1, steps // 5), seed=seed, device=str(self.device),
                                     precision=precision)
            if first and texts and self.model.config.patcher_type != "fixed":
                self._train_patcher(texts, args, quiet)
            trainer = Trainer(self.model, args, dataset, callbacks=callbacks)
            trainer.log = (lambda e: None) if quiet or trainer.rank else \
                (lambda e: print(f"  learning: step {e['step']}/{steps}, loss {e.get('loss', 0):.3f}", flush=True))
            trainer.train()
        return self

    def _train_patcher(self, texts, args, quiet):
        """Paper 5.2 stage 1: learn where to cut, freeze it, aim at about 3 bytes per patch."""
        if not quiet:
            print("  first: learning where to cut the text into patches")
        config = self.model.config
        patcher = Patcher(config.patcher_config())
        data = ByteDataset(texts, args.seq_len)
        short = TrainingArguments(**{**args.__dict__, "max_steps": 200, "warmup_steps": 20, "learning_rate": 3e-3,
                                     "output_dir": f"{args.output_dir}/patcher"})
        trainer = Trainer(patcher, short, data)
        trainer.log = lambda entry: None
        trainer.train()
        self.model.load_patcher(patcher)
        sample = [list(t.encode())[:512] for t in texts[:200] if t]
        cutter = BitsformerModel(config)                   # only to measure patch sizes
        cutter.load_patcher(patcher)
        config.entropy_threshold, _ = calibrate_threshold(cutter, sample, 3.0)

    def _prepare(self, data, first):
        """-> (dataset, texts for the patcher, settings of a new model)"""
        t, info = self.task, self.info
        if t == "write":
            if isinstance(data, str):
                data = [text for _, text in read_documents(data)] if os.path.exists(data) else [data]
            texts = [str(x) for x in data]
            if sum(len(x.encode()) for x in texts) < 16:
                raise ValueError("write needs more text than that")
            return ByteDataset(texts, 128), texts, {}
        if t == "chat":
            from .inference.chat_format import ChatCollator

            rows = _rows(data, 2, t)
            records = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
                       for q, a in rows]
            return TaskDataset(records, ChatCollator()), [f"{q} {a}" for q, a in rows], {}
        if t == "translate":
            rows = _rows(data, 2, t)
            return Seq2SeqCollator(rows), [x for r in rows for x in r], {"is_encoder_decoder": True}
        if t == "answer":
            rows = _rows(data, 3, t)
            records = []
            for question, passage, answer in rows:
                at = passage.find(answer)
                if at < 0 or not answer:
                    raise ValueError(f"the answer {answer!r} must be written in its passage")
                records.append({"question": question, "context": passage, "answer_start": at, "answer": answer})
            return TaskDataset(records, QuestionAnsweringCollator()), [f"{r[0]} {r[1]}" for r in rows], {}
        if t == "similar":
            rows = _rows(data, 2, t)
            records = [{"anchor": a, "positive": b} for a, b in rows]
            return TaskDataset(records, EmbeddingCollator()), [x for r in rows for x in r], {}
        if t == "classify":
            rows = _rows(data, 2, t)
            labels = self._labels([label for _, label in rows], first)
            records = [{"text": text, "label": label} for (text, _), label in zip(rows, labels)]
            names = info["labels"]
            return TaskDataset(records, ClassificationCollator(names)), [r[0] for r in rows], {"label_names": names}
        if t == "forecast":
            return self._series(data, first)
        inputs, targets = _pair(data, t)
        x = torch.as_tensor(inputs, dtype=torch.float32)
        if t in ("image", "caption"):
            x, config = self._images(x, first)
            if t == "caption":
                words = caption_batch([str(w) for w in targets])
                return TensorDataset(pixel_values=x, **words), None, config
            return self._classes("pixel_values", x, targets, first, config)
        if x.dim() != 2:
            raise ValueError(f"{t} needs {TASKS[t][2]}")
        if t == "audio":
            if first:
                info["frame"] = min(320, max(16, x.shape[1] // 16))
            return self._classes("input_values", x, targets, first, {"audio_frame_size": info["frame"]})
        if first:                                           # table: remember how to scale each column
            info["columns"] = x.shape[1]
            info["mean"], info["spread"] = x.mean(0).tolist(), x.std(0, unbiased=False).clamp_min(1e-6).tolist()
        return self._classes("features", self._scale(x), targets, first, {"state_dim": info["columns"]})

    def _labels(self, labels, first):
        labels = [str(x) for x in labels]
        if first:
            self.info["labels"] = sorted(set(labels))
            if len(self.info["labels"]) < 2:
                raise ValueError("give examples of at least two different labels")
        new = sorted(set(labels) - set(self.info["labels"]))
        if new:
            raise ValueError(f"new labels {new}; start a new Bitsformer to add labels")
        return labels

    def _classes(self, key, x, targets, first, config):
        names = self.info.get("labels")
        labels = self._labels(targets, first)
        names = self.info["labels"]
        y = torch.tensor([names.index(v) for v in labels])
        dataset = TensorDataset(**{key: x, "labels": y})
        return dataset, None, {**config, "label_names": names}

    def _images(self, x, first):
        if x.dim() == 3:                                    # grey images (N, H, W)
            x = x[:, None]
        if x.dim() != 4:
            raise ValueError("images must be (number, channels, height, width)")
        if first:
            h, w = x.shape[2:]
            shared = math.gcd(h, w)
            patch = max(p for p in range(1, shared + 1) if shared % p == 0 and p <= max(1, max(h, w) // 4))
            self.info["image"] = [x.shape[1], h, w, patch]
        channels, h, w, patch = self.info["image"]
        if list(x.shape[1:]) != [channels, h, w]:
            raise ValueError(f"images must be {channels} channels, {h} x {w}")
        return x, {"num_channels": channels, "image_size": max(h, w), "image_patch_size": patch}

    def _series(self, data, first):
        series = [data] if data and isinstance(data[0], (int, float)) else list(data)
        if first:
            shortest = min(len(s) for s in series)
            ahead = int(self.settings.pop("ahead", min(8, max(1, shortest // 4))))
            self.info["ahead"], self.info["past"] = ahead, min(32, shortest - ahead)
        past, ahead = self.info["past"], self.info["ahead"]
        if past < 4 or any(len(s) < past + ahead for s in series):
            raise ValueError(f"each series needs at least {max(past, 4) + ahead} numbers")
        windows = torch.cat([torch.tensor(s, dtype=torch.float32).unfold(0, past + ahead, 1) for s in series])
        dataset = TensorDataset(past_values=windows[:, :past, None], labels=windows[:, past:, None])
        return dataset, None, {"horizon": ahead, "series_patch": min(8, past)}

    def _scale(self, x):
        return (x - torch.tensor(self.info["mean"])) / torch.tensor(self.info["spread"])

    # ask --------------------------------------------------------------------
    def ask(self, question, passage: str | None = None, length: int = 100, sure: bool = False):
        """The answer. ``passage``: for "answer", or the second text for "similar".
        ``length``: most bytes to write. ``sure=True``: labels come as (label, confidence)."""
        if self.model is None:
            raise RuntimeError("teach it first with learn(), or open a saved one with Bitsformer.load(folder)")
        t, model = self.task, self.model
        model.eval()
        run = lambda name: build_pipeline(name, model)
        if t == "write":
            return run("text-generation")(question, max_new_bytes=length)[0]["generated_text"]
        if t == "chat":
            return run("chat")([{"role": "user", "content": question}], max_new_bytes=length)
        if t == "translate":
            return run("text2text-generation")(question, max_new_bytes=length)[0]["generated_text"]
        if t == "answer":
            if passage is None:
                raise ValueError("ask(question, passage)")
            return run("question-answering")(question, passage)["answer"]
        if t == "similar":
            if passage is None:
                raise ValueError("ask(text, other_text)")
            return run("sentence-similarity")(question, passage)
        if t == "classify":
            best = run("text-classification")(question)[0]
            return (best["label"], best["score"]) if sure else best["label"]
        x = torch.as_tensor(question, dtype=torch.float32)
        if t == "forecast":
            past = self.info["past"]
            if x.dim() != 1 or len(x) < past:
                raise ValueError(f"give at least the last {past} numbers")
            return run("time-series-forecasting")(x[None, -past:, None].to(model.device))[0, :, 0].tolist()
        if t in ("image", "caption"):
            if x.dim() == 2:
                x = x[None]
            x, _ = self._images(x[None] if x.dim() == 3 else x, False)
            if len(x) != 1:
                raise ValueError("ask about one image at a time")
            if t == "caption":
                return run("image-to-text")(x, max_new_bytes=length)[0]["generated_text"]
        else:
            if x.dim() != 1:
                raise ValueError("ask about one row or one waveform at a time")
            x = x[None] if t == "audio" else self._scale(x[None])
        with torch.no_grad():
            p = model(x.to(model.device)).logits[0].float().softmax(-1)
        best = int(p.argmax())
        label = self.info["labels"][best]
        return (label, float(p[best])) if sure else label

    # test -------------------------------------------------------------------
    def test(self, data) -> dict:
        """How good it is on data it did not learn from, in the same form as for learn().

        write: bits per byte (lower is better). forecast: average error (lower is better).
        similar: how often a text is closest to its own partner. Others: share of right answers."""
        if self.model is None:
            raise RuntimeError("teach it first with learn()")
        t = self.task
        if t == "write":
            from .evaluation.metrics import bits_per_byte

            if isinstance(data, str):
                data = [text for _, text in read_documents(data)] if os.path.exists(data) else [data]
            n = min(128, sum(len(x.encode()) for x in data))
            return {"bits_per_byte": bits_per_byte(self.model, data, (n,))[n]}
        if t in ("chat", "translate"):
            rows = _rows(data, 2, t)
            right = sum(self.ask(q, length=len(a.encode()) + 8) == a for q, a in rows)
        elif t == "classify":
            rows = _rows(data, 2, t)
            right = sum(self.ask(q) == str(a) for q, a in rows)
        elif t == "answer":
            rows = _rows(data, 3, t)
            right = sum(self.ask(q, p) == a for q, p, a in rows)
        elif t == "similar":
            rows = _rows(data, 2, t)
            embed = build_pipeline("feature-extraction", self.model)
            a = torch.stack([embed(x) for x, _ in rows])
            b = torch.stack([embed(y) for _, y in rows])
            right = int(((a @ b.T).argmax(1).cpu() == torch.arange(len(rows))).sum())
        elif t == "forecast":
            series = [data] if data and isinstance(data[0], (int, float)) else list(data)
            past, ahead = self.info["past"], self.info["ahead"]
            errors = []
            for s in series:
                for i in range(0, len(s) - past - ahead + 1, ahead):
                    guess = self.ask(s[i:i + past])
                    errors += [abs(g - v) for g, v in zip(guess, s[i + past:i + past + ahead])]
            if not errors:
                raise ValueError(f"each series needs at least {past + ahead} numbers")
            return {"average_error": sum(errors) / len(errors)}
        else:
            rows = list(zip(*_pair(data, t)))
            if t == "caption":
                right = sum(self.ask(x, length=len(a.encode()) + 8) == a for x, a in rows)
            else:
                right = sum(self.ask(x) == str(a) for x, a in rows)
        return {"right": right / len(rows), "examples": len(rows)}

    # save / load ------------------------------------------------------------
    def save(self, folder: str):
        if self.model is None:
            raise RuntimeError("nothing to save yet; call learn() first")
        self.model.save_pretrained(folder)
        with open(os.path.join(folder, SETTINGS_FILE), "w", encoding="utf-8") as f:
            json.dump({"task": self.task, "size": self.size, "patches": self.patches, "info": self.info}, f, indent=2)
        return folder

    @classmethod
    def load(cls, folder: str, device: str = "auto"):
        path = os.path.join(folder, SETTINGS_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{folder!r} was not saved by Bitsformer(...).save")
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        ai = cls(saved["task"], saved["size"], saved["patches"], device)
        ai.info = saved["info"]
        ai.model = AutoLM.from_pretrained(folder, device=ai.device)
        return ai
