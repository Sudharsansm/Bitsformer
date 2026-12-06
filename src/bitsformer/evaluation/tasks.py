"""Synthetic in-context learning and retrieval tasks. Each sample is (bytes, answer_start, answer_length)."""
from __future__ import annotations

import random
import string

import torch

from ..core.tokenization import PAD_ID


def lookback(rng, length=64, lag=4):
    """Periodic string: each byte equals the byte ``lag`` positions earlier."""
    unit = "".join(rng.choice(string.digits) for _ in range(lag))
    text = (unit * (length // lag + 2))[:length]
    return text.encode(), lag, length - lag


def induction(rng, length=24):
    """A random string, then the same string again."""
    s = "".join(rng.choice(string.ascii_lowercase) for _ in range(length))
    return f"{s}|{s}".encode(), length + 1, length


def recall(rng, pairs=4, key_len=2, value_len=4):
    """Associative recall: ab=1234;cd=5678;?cd=5678"""
    keys = set()
    while len(keys) < pairs:
        keys.add("".join(rng.choice(string.ascii_lowercase) for _ in range(key_len)))
    keys = sorted(keys)
    rng.shuffle(keys)
    table = {k: "".join(rng.choice(string.digits) for _ in range(value_len)) for k in keys}
    asked = rng.choice(keys)
    head = "".join(f"{k}={v};" for k, v in table.items()) + f"?{asked}="
    return (head + table[asked]).encode(), len(head), value_len


def copy(rng, kind=None):
    """Exact copy of a URL, identifier or number."""
    word = lambda n: "".join(rng.choice(string.ascii_lowercase) for _ in range(n))
    kind = kind or rng.choice(["url", "identifier", "number"])
    if kind == "url":
        s = f"https://{word(6)}.org/{word(5)}?id={rng.randrange(10**6)}"
    elif kind == "identifier":
        s = f"{word(4)}_{word(5).title()}{rng.randrange(1000)}"
    else:
        s = "".join(rng.choice(string.digits) for _ in range(16))
    head = f"{s}\n"
    return (head + s).encode(), len(head), len(s)


def needle(rng, length=512, digits=5):
    """A code hidden in filler text must be repeated at the end."""
    filler = "The sky is blue. The grass is green. We walk on. "
    body = (filler * (length // len(filler) + 1))[:length]
    code = "".join(rng.choice(string.digits) for _ in range(digits))
    at = rng.randrange(0, max(1, length - 40))
    body = body[:at] + f" The code is {code}. " + body[at:]
    head = body + " The code is "
    return (head + code).encode(), len(head), digits


TASKS = {"lookback": lookback, "induction": induction, "recall": recall, "copy": copy, "needle": needle}


def make_task(name: str, n: int, seed: int = 0, **kwargs) -> list:
    rng = random.Random(seed)
    return [TASKS[name](rng, **kwargs) for _ in range(n)]


class TaskData:
    """Endless training batches of one task (padding is ignored in the loss)."""

    def __init__(self, name: str, **kwargs):
        self.name, self.kwargs = name, kwargs

    def batch(self, batch_size, generator=None, seq_len=None):
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator))
        rows = [list(r[0]) for r in make_task(self.name, batch_size, seed, **self.kwargs)]
        width = max(map(len, rows))
        x = torch.tensor([r + [PAD_ID] * (width - len(r)) for r in rows])
        y = torch.tensor([r + [-100] * (width - len(r)) for r in rows])
        return {"input_ids": x, "labels": y}
