"""Chat format, instruction data and replies.

Each message is  SEP role "\n" content EOS.  Train on assistant bytes only.
Records: {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}"""
from __future__ import annotations

import torch

from ..core.tokenization import EOS_ID, PAD_ID, SEP_ID
from .decoding import stream


ROLES = ("system", "user", "assistant")


def encode_chat(messages, add_generation_prompt: bool = False):
    """-> (ids, mask). mask[i] is True for bytes the assistant must learn to write."""
    if not messages:
        raise ValueError("no messages")
    ids, mask = [], []
    for m in messages:
        if m.get("role") not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        head = [SEP_ID] + list(f"{m['role']}\n".encode())
        body = list(m["content"].encode()) + [EOS_ID]
        ids += head + body
        mask += [False] * len(head) + [m["role"] == "assistant"] * len(body)
    if add_generation_prompt:
        head = [SEP_ID] + list(b"assistant\n")
        ids += head
        mask += [False] * len(head)
    return ids, mask


class ChatCollator:
    def __init__(self, max_length: int = 1024):
        self.max_length = max_length

    def __call__(self, records):
        rows, labels = [], []
        for r in records:
            ids, mask = encode_chat(r["messages"])
            ids, mask = ids[-self.max_length:], mask[-self.max_length:]     # keep the newest turns
            if not any(mask[1:]):
                raise ValueError("a record has no assistant reply to learn")
            rows.append(ids)
            labels.append([i if m else -100 for i, m in zip(ids, mask)])
        width = max(map(len, rows))
        pad = lambda seqs, v: torch.tensor([s + [v] * (width - len(s)) for s in seqs])
        return {"input_ids": pad(rows, PAD_ID), "labels": pad(labels, -100)}


def chat(model, messages, max_new_bytes: int = 256, **kwargs) -> str:
    """The assistant's next reply as text."""
    ids, _ = encode_chat(messages, add_generation_prompt=True)
    return "".join(stream(model, ids, max_new_bytes=max_new_bytes, **kwargs))
