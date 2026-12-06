"""Every kind of data as bytes, through the paper's own architecture ("a byte from everything").

    ai = bf.ByteBitsformer("classify", "image")
    ai.learn((images, labels))          # images: (N, C, H, W) or (N, H, W)
    ai.ask(one_image)                   # -> label

The data is written out as bytes, and the byte model of the paper (patcher, local encoder, global model
with a local window, and for writing the local decoder) reads it. Nothing media-specific sits inside the model.

    task       data kind                 learn() takes                       ask() gives
    classify   image video audio         (inputs, labels)                    a label
               series table
    describe   image video audio         (inputs, texts)                     a text
               series table
    make       image video audio         (texts, signals)                    a signal of the learned size
    forecast   series                    list of numbers (or lists)          the next numbers
    segment    image                     (images, masks of class numbers)    a mask

Limits: a byte per number means 8-bit precision; long signals are long byte strings (a 32 x 32 colour image is
3072 bytes), so this is practical for small signals only; no object detection or decision model is built this
way. The older tensor-based models stay available for larger inputs.
"""
from __future__ import annotations

import json
import math
import os
import tempfile

import torch

from .core.devices import pick_device
from .core.presets import get_config
from .core.tokenization import EOS_ID, PAD_ID, SEP_ID
from .models.auto import AutoForTask, AutoLM
from .multimodal.byte_media import audio_to_bytes, bytes_to_audio
from .patch.boundaries import calibrate_threshold
from .patch.patcher import Patcher
from .training.collators import TaskDataset
from .training.data import ByteDataset
from .training.trainer import Trainer, TrainingArguments

KINDS = ("image", "video", "audio", "series", "table")
TASKS = {"classify": KINDS, "describe": KINDS, "make": ("image", "video", "audio"),
         "forecast": ("series",), "segment": ("image",)}
SETTINGS_FILE = "bytes.json"
_LIMIT = 4.0                                   # numbers are kept between -4 and +4 spreads


def _quantise(z: torch.Tensor) -> list:
    return ((z.float().clamp(-_LIMIT, _LIMIT) + _LIMIT) / (2 * _LIMIT) * 255).round().long().flatten().tolist()


def _dequantise(values) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32) / 255 * (2 * _LIMIT) - _LIMIT


def to_bytes(kind: str, value, stats: dict | None = None):
    """-> (list of ints 0-255, stats needed to undo it). Images and video may be uint8 or floats in [0, 1]."""
    x = torch.as_tensor(value)
    if kind in ("image", "video"):
        rank = 3 if kind == "image" else 4
        if x.dim() == rank - 1:
            x = x.unsqueeze(-3)                                  # add a channel axis
        if x.dim() != rank:
            raise ValueError(f"a {kind} needs {'(channels, height, width)' if rank == 3 else '(frames, channels, height, width)'}")
        if x.dtype != torch.uint8:
            x = (x.float().clamp(0, 1) * 255).round().to(torch.uint8)
        return x.movedim(-3, -1).flatten().tolist(), {"shape": list(x.shape)}
    if x.dim() != 1 and kind != "series":
        raise ValueError(f"a {kind} must be a flat list of numbers")
    x = x.float()
    if kind == "audio":
        return audio_to_bytes(x), {"length": len(x)}
    if kind == "series":
        x = x.reshape(len(x), -1)
        mean = x.mean(0) if stats is None else torch.tensor(stats["mean"])
        spread = x.std(0, unbiased=False).clamp_min(1e-6) if stats is None else torch.tensor(stats["spread"])
        return _quantise((x - mean) / spread), {"mean": mean.tolist(), "spread": spread.tolist()}
    if stats is None:
        raise ValueError("table rows need the column statistics learned by learn()")
    z = (x - torch.tensor(stats["mean"])) / torch.tensor(stats["spread"])
    return _quantise(z), {}


def from_bytes(kind: str, values, shape=None, stats: dict | None = None) -> torch.Tensor:
    """Undo ``to_bytes``. ``shape`` is (channels, height, width), or (frames, ...) for video."""
    if kind in ("image", "video"):
        data = torch.as_tensor(values, dtype=torch.uint8)
        return data.reshape(*shape[:-3], *shape[-2:], shape[-3]).movedim(-1, -3)
    if kind == "audio":
        return bytes_to_audio(list(values))
    x = _dequantise(values)
    if stats:
        x = x.reshape(-1, len(stats["mean"])) * torch.tensor(stats["spread"]) + torch.tensor(stats["mean"])
    return x


def _pad(rows, value):
    width = max(map(len, rows))
    return torch.tensor([r + [value] * (width - len(r)) for r in rows])


class _Classify:
    def __call__(self, records):
        rows = [r[0] for r in records]
        ids = _pad(rows, PAD_ID)
        return {"input_ids": ids, "attention_mask": _pad([[1] * len(r) for r in rows], 0),
                "labels": torch.tensor([r[1] for r in records])}


class _Prefix:
    """prefix bytes, SEP, target bytes, EOS: only the target is learned."""

    def __call__(self, records):
        rows, labels = [], []
        for head, body in records:
            head, body = list(head) + [SEP_ID], list(body) + [EOS_ID]
            rows.append(head + body)
            labels.append([-100] * len(head) + body)
        return {"input_ids": _pad(rows, PAD_ID), "labels": _pad(labels, -100)}


class _Segment:
    def __call__(self, records):
        rows = [r[0] for r in records]
        return {"input_ids": _pad(rows, PAD_ID), "attention_mask": _pad([[1] * len(r) for r in rows], 0),
                "labels": _pad([r[1] for r in records], -100)}


class ByteBitsformer:
    """task: classify, describe, make, forecast or segment. kind: image, video, audio, series or table.
    patches: "fixed" (default; every 4 bytes) or "adaptive" (a patcher is trained on your bytes first)."""

    def __init__(self, task: str = "classify", kind: str = "image", size: str = "nano", patches: str = "fixed",
                 device: str = "auto", **settings):
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}; choose one of: {', '.join(TASKS)}")
        if kind not in TASKS[task]:
            raise ValueError(f"{task} works on {', '.join(TASKS[task])}, not {kind!r}")
        if patches not in ("fixed", "adaptive"):
            raise ValueError('patches must be "fixed" or "adaptive"')
        get_config(size)
        self.task, self.kind, self.size, self.patches, self.settings = task, kind, size, patches, dict(settings)
        self.model, self.info = None, {}
        self.device = pick_device(device)

    def __repr__(self):
        state = "not trained" if self.model is None else f"{self.model.num_parameters():,} parameters"
        return f"ByteBitsformer(task={self.task!r}, kind={self.kind!r}, size={self.size!r}, {state})"

    # data -------------------------------------------------------------------
    def _encode(self, value):
        return to_bytes(self.kind, value, self.info.get("stats") if self.kind == "table" else None)

    def _labels(self, labels, first):
        labels = [str(x) for x in labels]
        if first:
            self.info["labels"] = sorted(set(labels))
            if len(self.info["labels"]) < 2:
                raise ValueError("give examples of at least two different labels")
        new = sorted(set(labels) - set(self.info["labels"]))
        if new:
            raise ValueError(f"new labels {new}; start a new ByteBitsformer to add labels")
        return [self.info["labels"].index(x) for x in labels]

    def _prepare(self, data, first):
        """-> (dataset, rows of bytes for the patcher, model settings)"""
        t, k = self.task, self.kind
        if t == "forecast":
            return self._windows(data, first)
        if not isinstance(data, (tuple, list)) or len(data) != 2 or len(data[0]) != len(data[1]) or not len(data[0]):
            raise ValueError(f"{t} needs (inputs, answers) of the same length: see the module help")
        inputs, answers = data
        if first and k == "table":
            x = torch.as_tensor(inputs, dtype=torch.float32)
            self.info["stats"] = {"mean": x.mean(0).tolist(),
                                  "spread": x.std(0, unbiased=False).clamp_min(1e-6).tolist()}
        if t == "make":
            records = []
            for text, signal in zip(inputs, answers):
                values, meta = to_bytes(k, signal)
                self._check_shape(meta, first)
                records.append((list(str(text).encode()), values))
            return TaskDataset(records, _Prefix()), [r[1] for r in records], {}
        rows, metas = zip(*(self._encode(v) for v in inputs))
        self._check_shape(metas[0], first)
        if t == "classify":
            ids = self._labels(answers, first)
            return (TaskDataset(list(zip(rows, ids)), _Classify()), list(rows),
                    {"label_names": self.info["labels"]})
        if t == "describe":
            records = [(r, list(str(a).encode())) for r, a in zip(rows, answers)]
            return TaskDataset(records, _Prefix()), list(rows), {}
        masks = [torch.as_tensor(m).long() for m in answers]                       # segment
        channels = metas[0]["shape"][-3]
        records = [(r, m.repeat_interleave(channels).tolist()) for r, m in zip(rows, masks)]
        if any(len(r[0]) != len(r[1]) for r in records):
            raise ValueError("each mask must be (height, width), like its image")
        if first:
            self.info["classes"] = int(max(m.max() for m in masks)) + 1
        return TaskDataset(records, _Segment()), list(rows), {"num_labels": self.info["classes"]}

    def _check_shape(self, meta, first):
        shape = meta.get("shape") or meta.get("length")
        if first and "shape" not in self.info:
            self.info["shape"] = shape
        elif self.info.get("shape") != shape and self.task != "describe" or (
                self.task == "describe" and self.kind in ("image", "video") and self.info.get("shape") != shape):
            raise ValueError(f"every {self.kind} must have the same size: {self.info.get('shape')}")

    def _windows(self, data, first):
        series = [data] if data and isinstance(data[0], (int, float)) else list(data)
        if first:
            shortest = min(len(s) for s in series)
            ahead = int(self.settings.pop("ahead", min(8, max(1, shortest // 4))))
            self.info["ahead"], self.info["past"] = ahead, min(32, shortest - ahead)
        past, ahead = self.info["past"], self.info["ahead"]
        if past < 4 or any(len(s) < past + ahead for s in series):
            raise ValueError(f"each series needs at least {max(past, 4) + ahead} numbers")
        records = []
        for s in series:
            x = torch.tensor(s, dtype=torch.float32)
            for w in x.unfold(0, past + ahead, max(1, ahead // 2)):
                values, stats = to_bytes("series", w[:past])
                answer, _ = to_bytes("series", w[past:], stats)
                records.append((values, answer))
        return TaskDataset(records, _Prefix()), [r[0] + r[1] for r in records], {}

    # learn ------------------------------------------------------------------
    def learn(self, data, steps: int = 600, batch_size: int = 16, speed: float | None = None,
              quiet: bool = False, seed: int = 0, precision: str = "fp32", callbacks=None):
        """Train on ``data``. Call again to keep learning."""
        torch.manual_seed(seed)
        speed = speed or (1e-3 if self.size == "nano" else 3e-4)
        first = self.model is None
        dataset, rows, config = self._prepare(data, first)
        if first:
            fixed = {"patcher_type": "fixed", "fixed_patch_len": 4} if self.patches == "fixed" else {}
            cfg = get_config(self.size, **{**fixed, **config, **self.settings})
            if self.task == "classify":
                self.model = AutoForTask.from_config("sequence-classification", cfg)
            elif self.task == "segment":
                self.model = AutoForTask.from_config("token-classification", cfg)
            else:
                self.model = AutoLM.from_config(cfg)
        length = max(len(r) for r in rows) + 64
        with tempfile.TemporaryDirectory() as scratch:
            args = TrainingArguments(output_dir=scratch, max_steps=steps, batch_size=batch_size, seq_len=length,
                                     learning_rate=speed, warmup_steps=max(1, steps // 10),
                                     logging_steps=max(1, steps // 5), seed=seed, device=str(self.device),
                                     precision=precision)
            if first and self.model.config.patcher_type != "fixed":
                self._train_patcher(rows, args, quiet)
            trainer = Trainer(self.model, args, dataset, callbacks=callbacks)
            trainer.log = (lambda e: None) if quiet or trainer.rank else \
                (lambda e: print(f"  learning: step {e['step']}/{steps}, loss {e.get('loss', 0):.3f}", flush=True))
            trainer.train()
        return self

    def _train_patcher(self, rows, args, quiet):
        """Paper 5.2 stage 1 on the bytes of this data."""
        if not quiet:
            print("  first: learning where to cut the bytes into patches")
        from .core.model import BitsformerModel

        config = self.model.config
        data = ByteDataset.__new__(ByteDataset)
        data.ids = torch.tensor([b for r in rows for b in list(r) + [EOS_ID]], dtype=torch.long)
        data.seq_len = min(256, len(data.ids))
        patcher = Patcher(config.patcher_config())
        short = TrainingArguments(**{**args.__dict__, "max_steps": 200, "warmup_steps": 20, "learning_rate": 3e-3,
                                     "seq_len": data.seq_len, "output_dir": f"{args.output_dir}/patcher"})
        trainer = Trainer(patcher, short, data)
        trainer.log = lambda entry: None
        trainer.train()
        self.model.load_patcher(patcher)
        cutter = BitsformerModel(config)
        cutter.load_patcher(patcher)
        config.entropy_threshold, _ = calibrate_threshold(cutter, [list(r)[:512] for r in rows[:100]], 3.0)

    # ask --------------------------------------------------------------------
    @torch.no_grad()
    def ask(self, value, length: int | None = None, sure: bool = False):
        """The answer for one input (see the table at the top of this file)."""
        if self.model is None:
            raise RuntimeError("teach it first with learn(), or open a saved one with ByteBitsformer.load(folder)")
        from .inference.generation import generate_ids

        t, model = self.task, self.model.eval()
        dev = model.device
        if t == "make":
            prompt = list(str(value).encode()) + [SEP_ID]
            shape = self.info["shape"]
            count = int(math.prod(shape)) if isinstance(shape, list) else int(shape)
            out = generate_ids(model, torch.tensor([prompt], device=dev), max_new_bytes=count, temperature=0.0,
                               eos_token_id=None, banned=(256, 257, 258, 259))
            return from_bytes(self.kind, out[0, len(prompt):].tolist(), shape if isinstance(shape, list) else None)
        values, meta = self._encode(value)
        if t == "forecast":
            prompt = values + [SEP_ID]
            out = generate_ids(model, torch.tensor([prompt], device=dev), max_new_bytes=self.info["ahead"],
                               temperature=0.0, eos_token_id=None, banned=(256, 257, 258, 259))
            return from_bytes("series", out[0, len(prompt):].tolist(), stats=meta).flatten().tolist()
        if t == "describe":
            prompt = values + [SEP_ID]
            out = generate_ids(model, torch.tensor([prompt], device=dev), max_new_bytes=length or 64,
                               temperature=0.0, eos_token_id=EOS_ID)
            return bytes(b for b in out[0, len(prompt):].tolist() if b < 256).decode("utf-8", "replace")
        ids = torch.tensor([values], device=dev)
        logits = model(ids).logits[0].float()
        if t == "segment":
            channels = meta["shape"][0]
            mask = logits.argmax(-1).reshape(-1, channels).mode(1).values
            return mask.reshape(meta["shape"][1:])
        p = logits.softmax(-1)
        best = int(p.argmax())
        label = self.info["labels"][best]
        return (label, float(p[best])) if sure else label

    # test -------------------------------------------------------------------
    def test(self, data) -> dict:
        """Share of right answers (classify, segment: pixel share), mean error (forecast), exact text (describe)."""
        t = self.task
        if self.model is None:
            raise RuntimeError("teach it first with learn()")
        if t == "forecast":
            series = [data] if data and isinstance(data[0], (int, float)) else list(data)
            past, ahead = self.info["past"], self.info["ahead"]
            errors = [abs(g - v) for s in series for i in range(0, len(s) - past - ahead + 1, ahead)
                      for g, v in zip(self.ask(s[i:i + past]), s[i + past:i + past + ahead])]
            return {"average_error": sum(errors) / len(errors)}
        inputs, answers = data
        if t == "make":
            errors = [float((self.ask(a).float() - torch.as_tensor(b).float()).abs().mean()) for a, b in zip(inputs, answers)]
            return {"average_error": sum(errors) / len(errors)}
        if t == "segment":
            right = [float((self.ask(x) == torch.as_tensor(m)).float().mean()) for x, m in zip(inputs, answers)]
            return {"right": sum(right) / len(right), "examples": len(right)}
        if t == "describe":
            right = sum(self.ask(x, length=len(str(a).encode()) + 8) == str(a) for x, a in zip(inputs, answers))
        else:
            right = sum(self.ask(x) == str(a) for x, a in zip(inputs, answers))
        return {"right": right / len(inputs), "examples": len(inputs)}

    # save / load ------------------------------------------------------------
    def save(self, folder: str):
        if self.model is None:
            raise RuntimeError("nothing to save yet; call learn() first")
        self.model.save_pretrained(folder)
        with open(os.path.join(folder, SETTINGS_FILE), "w", encoding="utf-8") as f:
            json.dump({"task": self.task, "kind": self.kind, "size": self.size, "patches": self.patches,
                       "info": self.info}, f, indent=2)
        return folder

    @classmethod
    def load(cls, folder: str, device: str = "auto"):
        path = os.path.join(folder, SETTINGS_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{folder!r} was not saved by ByteBitsformer(...).save")
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        ai = cls(saved["task"], saved["kind"], saved["size"], saved["patches"], device)
        ai.info = saved["info"]
        ai.model = AutoLM.from_pretrained(folder, device=ai.device)
        return ai
