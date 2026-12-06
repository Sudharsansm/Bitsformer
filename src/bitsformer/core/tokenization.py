"""Raw UTF-8 bytes (no vocabulary file), plus a small subword tokenizer for the dense baseline."""
from __future__ import annotations

import json
import os
from collections import Counter

import torch


PAD_ID, BOS_ID, EOS_ID, SEP_ID = 256, 257, 258, 259


class ByteTokenizer:
    pad_token_id, bos_token_id, eos_token_id, sep_token_id = PAD_ID, BOS_ID, EOS_ID, SEP_ID
    vocab_size = 260

    def encode(self, text, add_bos: bool = False, add_eos: bool = False) -> list:
        data = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        return ([BOS_ID] if add_bos else []) + list(data) + ([EOS_ID] if add_eos else [])

    def decode(self, ids, errors: str = "replace") -> str:
        ids = ids.tolist() if torch.is_tensor(ids) else ids
        return bytes(i for i in ids if i < 256).decode("utf-8", errors=errors)

    def __call__(self, text, return_tensors=None, padding: bool = False):
        batch = [text] if isinstance(text, (str, bytes)) else list(text)
        rows = [self.encode(t) for t in batch]
        width = max(map(len, rows))
        if padding or return_tensors == "pt":
            if not padding and len({len(r) for r in rows}) > 1:
                raise ValueError("texts differ in length; pass padding=True")
            mask = [[1] * len(r) + [0] * (width - len(r)) for r in rows]
            rows = [r + [PAD_ID] * (width - len(r)) for r in rows]
        else:
            mask = [[1] * len(r) for r in rows]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor(rows), "attention_mask": torch.tensor(mask)}
        if isinstance(text, (str, bytes)):
            return {"input_ids": rows[0], "attention_mask": mask[0]}
        return {"input_ids": rows, "attention_mask": mask}


class SubwordTokenizer:
    """Small byte-pair-encoding tokenizer, for the paper's subword dense baseline (Table 3)."""

    def __init__(self, merges=None):
        self.merges = [tuple(m) for m in (merges or [])]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.pieces = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.pieces[260 + i] = self.pieces[a] + self.pieces[b]
        self.pad_token_id, self.eos_token_id = PAD_ID, EOS_ID

    @property
    def vocab_size(self):
        return 260 + len(self.merges)

    @staticmethod
    def _merge(ids, pair, new):
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    @classmethod
    def train(cls, texts, vocab_size: int = 1024):
        seqs = [list(t.encode("utf-8")) for t in texts]
        merges = []
        while 260 + len(merges) < vocab_size:
            counts = Counter()
            for s in seqs:
                counts.update(zip(s, s[1:]))
            if not counts:
                break
            pair, n = counts.most_common(1)[0]
            if n < 2:
                break
            seqs = [cls._merge(s, pair, 260 + len(merges)) for s in seqs]
            merges.append(pair)
        return cls(merges)

    def encode(self, text, add_eos: bool = False) -> list:
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            best = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            ids = self._merge(ids, best, 260 + self.ranks[best])
        return ids + ([EOS_ID] if add_eos else [])

    def decode(self, ids, errors="replace") -> str:
        return b"".join(self.pieces.get(int(i), b"") for i in ids).decode("utf-8", errors=errors)

    def save_pretrained(self, folder):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "subword.json"), "w") as f:
            json.dump({"merges": self.merges}, f)

    @classmethod
    def from_pretrained(cls, folder):
        with open(os.path.join(folder, "subword.json")) as f:
            return cls(json.load(f)["merges"])


class AutoTokenizer:
    """``AutoTokenizer.from_pretrained(folder)``: the subword tokenizer if the folder holds one, else bytes."""

    @staticmethod
    def from_pretrained(folder: str = None):
        if folder and os.path.exists(os.path.join(folder, "subword.json")):
            return SubwordTokenizer.from_pretrained(folder)
        return ByteTokenizer()
