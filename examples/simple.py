"""Bitsformer in easy words: every task, learned and then tested on examples it did not see.

    python examples/simple.py              # all tasks (about 20 minutes on a 2-core CPU)
    python examples/simple.py classify     # one task

The data is made up and very easy. It shows each call works and learns, not how good Bitsformer is."""
import math
import random
import sys
import time

import torch

import bitsformer as bf

R = random.Random(0)
GOOD = ["good", "great", "nice", "lovely", "fine"]
BAD = ["bad", "awful", "poor", "ugly", "sad"]
THINGS = ["film", "book", "meal", "song", "game", "room", "day", "car", "phone", "trip"]


def classify():
    rows = [(f"{R.choice(['a', 'the', 'this', 'my', 'that'])} {w} {t}", label)
            for label, words in (("happy", GOOD), ("unhappy", BAD)) for w in words for t in THINGS]
    R.shuffle(rows)
    return rows[20:], rows[:20]


def translate():
    rows = [(f"{n:04d}", f"{n:04d}"[::-1]) for n in R.sample(range(10000), 3100)]
    return rows[100:], rows[:50]


def chat():
    rows = [(f"color of {t}?", c) for t, c in zip(THINGS, ["red", "blue", "gold", "pink", "gray"] * 2)]
    return rows, rows                       # facts to remember, so tested on the same questions


def answer():
    def row():
        a, b = R.sample(["ann", "bob", "eve", "raj", "mia", "sam"], 2)
        x, y = R.sample(range(10, 99), 2)
        return (f"{a}?", f"{a} has {x}. {b} has {y}.", str(x)) if R.random() < 0.5 else \
               (f"{b}?", f"{a} has {x}. {b} has {y}.", str(y))
    rows = [row() for _ in range(2050)]
    return rows[50:], rows[:50]


def similar():
    def row():
        code = f"{R.randrange(100000):05d}"
        return f"order {code}", f"id: {code}"
    rows = [row() for _ in range(2020)]
    return rows[20:], rows[:20]


def _pictures(n, seed):
    g = torch.Generator().manual_seed(seed)
    colour = torch.randint(0, 3, (n,), generator=g)
    x = torch.rand(n, 3, 16, 16, generator=g) * 0.2
    for i in range(n):
        r, c = torch.randint(0, 9, (2,), generator=g).tolist()
        x[i, colour[i], r:r + 8, c:c + 8] = 1.0
    return x, [["red", "green", "blue"][k] for k in colour]


def image():
    return _pictures(1000, 1), _pictures(100, 2)


def caption():
    x, y = _pictures(1500, 3)
    t, u = _pictures(50, 4)
    return (x, [f"a {c} box" for c in y]), (t, [f"a {c} box" for c in u])


def audio():
    def sounds(n, seed):
        g = torch.Generator().manual_seed(seed)
        pitch = torch.randint(0, 3, (n,), generator=g)
        t = torch.arange(640) / 8000
        freq = torch.tensor([200.0, 600.0, 1500.0])[pitch]
        phase = torch.rand(n, 1, generator=g) * 6.28
        x = torch.sin(2 * math.pi * freq[:, None] * t + phase) + 0.05 * torch.randn(n, 640, generator=g)
        return x, [["low", "middle", "high"][k] for k in pitch]
    return sounds(900, 5), sounds(100, 6)


def forecast():
    wave = lambda start, n: [math.sin((start + i) * 2 * math.pi / 12) * 5 + 20 for i in range(n)]
    return [wave(s, 80) for s in range(12)], [wave(3.5, 80)]


def table():
    def rows(n, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.rand(n, 3, generator=g) * torch.tensor([100.0, 10.0, 1.0])
        return x.tolist(), ["yes" if a / 100 + b / 10 > 1 else "no" for a, b, _ in x.tolist()]
    return rows(2000, 7), rows(200, 8)


def write():
    text = "the sun is hot. the sea is wet. the ice is cold. " * 80
    return [text], [text[:400]]


DATA = {f.__name__: f for f in (write, chat, translate, classify, answer, similar, image, audio, caption,
                                forecast, table)}

if __name__ == "__main__":
    torch.set_num_threads(2)
    for name in sys.argv[1:] or DATA:
        began = time.time()
        train, held_out = DATA[name]()
        ai = bf.Bitsformer(name).learn(train, quiet=True)
        print(f"{name:10s} {ai.test(held_out)}  ({time.time() - began:.0f} s)", flush=True)
