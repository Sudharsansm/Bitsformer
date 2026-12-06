"""Documents -> byte batches. Splits are by document, with deduplication and a manifest (5.1)."""
from __future__ import annotations

import hashlib
import json
import os
import random

import torch

from ..core.tokenization import BOS_ID, EOS_ID, PAD_ID


def read_documents(path: str, extensions=(".txt", ".md", ".py", ".jsonl")) -> list:
    """A file or folder -> list of (source_name, text). ``.jsonl`` lines need a "text" field."""
    if os.path.isdir(path):
        files = sorted(os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs if f.endswith(extensions))
    elif os.path.isfile(path):
        files = [path]
    else:
        raise FileNotFoundError(path)
    docs = []
    for name in files:
        with open(name, encoding="utf-8", errors="replace") as f:
            if name.endswith(".jsonl"):
                for i, line in enumerate(f):
                    if line.strip():
                        docs.append((f"{name}:{i + 1}", json.loads(line)["text"]))
            else:
                docs.append((name, f.read()))
    docs = [(n, t) for n, t in docs if t.strip()]
    if not docs:
        raise ValueError(f"no text found in {path}")
    return docs


def deduplicate(docs: list) -> list:
    seen, out = set(), []
    for name, text in docs:
        key = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            out.append((name, text))
    return out


def split_documents(docs: list, val_fraction: float = 0.05, seed: int = 0):
    """Split by document, never inside one."""
    order = list(docs)
    random.Random(seed).shuffle(order)
    n_val = max(1, int(round(len(order) * val_fraction))) if len(order) > 1 and val_fraction > 0 else 0
    return order[n_val:], order[:n_val]


def manifest(train: list, val: list, **info) -> dict:
    """Facts the paper asks to report. Pass licence=, languages=, domain= yourself."""
    size = lambda docs: sum(len(t.encode("utf-8")) for _, t in docs)
    return {"train_bytes": size(train), "val_bytes": size(val), "train_documents": len(train),
            "val_documents": len(val), "split": "by document", "deduplication": "whitespace-normalised sha256",
            **info}


class ByteDataset:
    """Documents joined with EOS; random windows of ``seq_len`` bytes. Labels equal inputs."""

    def __init__(self, texts, seq_len: int = 256, tokenizer=None):
        ids = []
        for t in texts:
            t = t[1] if isinstance(t, tuple) else t
            ids += tokenizer.encode(t) if tokenizer else list(t.encode("utf-8"))
            # EOS (258) is shared by the byte and subword vocabularies
            ids.append(EOS_ID)
        if len(ids) < 2:
            raise ValueError("not enough data")
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.seq_len = seq_len

    def batch(self, batch_size: int, generator=None, seq_len: int | None = None):
        n = min(seq_len or self.seq_len, len(self.ids))
        starts = torch.randint(0, len(self.ids) - n + 1, (batch_size,), generator=generator)
        x = torch.stack([self.ids[s:s + n] for s in starts.tolist()])
        return {"input_ids": x, "labels": x.clone()}

    def eval_batches(self, batch_size: int, max_batches: int = 20, seq_len: int | None = None):
        n = min(seq_len or self.seq_len, len(self.ids))
        windows = [self.ids[i:i + n] for i in range(0, len(self.ids) - n + 1, n)]
        for i in range(0, min(len(windows), batch_size * max_batches), batch_size):
            x = torch.stack(windows[i:i + batch_size])
            yield {"input_ids": x, "labels": x.clone()}


class Seq2SeqCollator:
    """(source, target) text pairs -> tensors, bucketed by length; reports padding waste."""

    def __init__(self, pairs):
        if not pairs:
            raise ValueError("no pairs")
        self.pairs = sorted(((list(s.encode()), list(t.encode())) for s, t in pairs),
                            key=lambda p: (len(p[0]), len(p[1])))
        self.padding_waste = 0.0

    def batch(self, batch_size: int, generator=None, seq_len=None):
        hi = max(1, len(self.pairs) - batch_size + 1)
        i = int(torch.randint(0, hi, (1,), generator=generator))
        return self.collate(self.pairs[i:i + batch_size])

    def collate(self, rows):
        def pad(seqs, value):
            width = max(map(len, seqs))
            return torch.tensor([s + [value] * (width - len(s)) for s in seqs])

        # logits[:, i] predicts labels[:, i + 1]; the decoder reads BOS + target + one PAD
        batch = {"input_ids": pad([s for s, _ in rows], PAD_ID),
                 "decoder_input_ids": pad([[BOS_ID] + t + [PAD_ID] for _, t in rows], PAD_ID),
                 "labels": pad([[BOS_ID] + t + [EOS_ID] for _, t in rows], -100)}
        batch["attention_mask"] = (batch["input_ids"] != PAD_ID).long()
        total = batch["input_ids"].numel()
        self.padding_waste = 1.0 - float(batch["attention_mask"].sum()) / total
        return batch
