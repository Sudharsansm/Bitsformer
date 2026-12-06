from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..inference.generation import generate_ids
from ..core.tokenization import PAD_ID


@torch.no_grad()
def bits_per_byte(model, texts, context_lengths=(256, 1024), max_windows: int = 32) -> dict:
    """Validation bits per byte at several context lengths. ``texts``: str or bytes."""
    model.eval()
    data = []
    for t in texts:
        data += list(t.encode() if isinstance(t, str) else t)
    result = {}
    for length in context_lengths:
        if length > len(data) or length < 2:
            continue
        nll, n = 0.0, 0
        for i in range(0, len(data) - length + 1, length)[:max_windows]:
            x = torch.tensor([data[i:i + length]], device=model.device)
            logits = model(x).logits[0, :-1].float()
            nll += float(F.cross_entropy(logits, x[0, 1:], reduction="sum"))
            n += length - 1
        result[length] = nll / n / math.log(2)
    return result


@torch.no_grad()
def task_accuracy(model, samples, batch_size: int = 32, generate: bool = False) -> dict:
    """Byte accuracy and exact-match on the answer bytes (teacher forced, or free-running if generate)."""
    model.eval()
    right = total = exact = 0
    if generate:
        for data, start, length in samples:
            prompt = torch.tensor([list(data[:start])], device=model.device)
            out = generate_ids(model, prompt, max_new_bytes=length, eos_token_id=None)[0, start:].tolist()
            hits = [a == b for a, b in zip(out, data[start:start + length])]
            right, total, exact = right + sum(hits), total + length, exact + (sum(hits) == length)
    else:
        for i in range(0, len(samples), batch_size):
            rows = samples[i:i + batch_size]
            width = max(len(r[0]) for r in rows)
            x = torch.tensor([list(r[0]) + [PAD_ID] * (width - len(r[0])) for r in rows], device=model.device)
            pred = model(x).logits.argmax(-1)
            for j, (_, start, length) in enumerate(rows):
                hits = pred[j, start - 1:start + length - 1] == x[j, start:start + length]
                right, total, exact = right + int(hits.sum()), total + length, exact + int(hits.all())
    return {"byte_accuracy": right / max(total, 1), "exact_match": exact / max(len(samples), 1)}
