"""Toy learning checks for the 2.0 features. Every score is on data not used for training.

    python examples/advanced_features.py [names...]
"""
import contextlib
import io
import os
import random
import sys
import tempfile

import torch

import bitsformer as bf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from all_model_types import config, fit, squares, word  # noqa: E402


def moe(rng):
    rows = []
    for _ in range(2200):
        label = rng.randrange(2)
        rows.append({"text": f"{word(rng, 4)} {['bad', 'good'][label]} {word(rng, 4)}", "label": label})
    collate = bf.ClassificationCollator()
    m = bf.BitsformerForSequenceClassification(config(num_experts=4))
    fit(m, bf.TaskDataset(rows[200:], collate))
    with torch.no_grad():
        batch = collate(rows[:200])
        return "accuracy with 4 experts", float((m(**batch).logits.argmax(-1) == batch["labels"]).float().mean())


def _chat_records(rng, n, answer):
    out = []
    for _ in range(n):
        w = word(rng, 3, "abcdef")
        out.append({"messages": [{"role": "user", "content": w}, {"role": "assistant", "content": answer(w)}]})
    return out


def chat_and_lora(rng):
    """Train a chat model to repeat a word, then teach it with LoRA to answer in capitals."""
    m = bf.create("nano", patcher_type="fixed", fixed_patch_len=1)
    fit(m, bf.TaskDataset(_chat_records(rng, 2000, lambda w: w), bf.ChatCollator()), steps=800)
    test = [word(rng, 3, "abcdef") for _ in range(50)]
    score = lambda f: sum(bf.chat(m, [{"role": "user", "content": w}], max_new_bytes=8) == f(w) for w in test) / 50
    base = score(lambda w: w)
    trainable = bf.apply_lora(m, r=8)
    fit(m, bf.TaskDataset(_chat_records(rng, 2000, str.upper), bf.ChatCollator()), steps=600, lr=3e-3)
    return (f"repeat {base:.2f}; capitals after LoRA ({trainable} of {m.num_parameters()} weights trained)",
            score(str.upper))


def vision_chat(rng):
    """Two images, each with a coloured square; the question says which image to describe."""
    g = torch.Generator().manual_seed(0)
    x, _, colour = squares(3000, g)
    pairs = torch.stack([x[:1500], x[1500:]], 1)
    colours = torch.stack([colour[:1500], colour[1500:]], 1)
    which = torch.randint(0, 2, (1500,), generator=g)
    question = lambda i: [{"role": "user", "content": f"image {int(which[i]) + 1}?"}]
    answer = lambda i: ["red", "green"][int(colours[i, which[i]])]
    collate = bf.ChatCollator()

    class Data:
        def batch(self, size, generator=None, seq_len=None):
            rows = torch.randint(100, 1500, (size,), generator=generator)
            t = collate([{"messages": question(i) + [{"role": "assistant", "content": answer(i)}]}
                         for i in rows.tolist()])
            return {"pixel_values": pairs[rows], "decoder_input_ids": t["input_ids"], "labels": t["labels"]}

    m = bf.AutoForTask.from_config("vision-chat", config(vision_stem="conv"))
    fit(m, Data(), steps=900)
    return "right colour of the asked image", sum(
        m.chat(pairs[i:i + 1], question(i), max_new_bytes=8) == answer(i) for i in range(100)) / 100


def segmentation(rng):
    g = torch.Generator().manual_seed(1)
    x, _, colour = squares(1200, g)
    mask = torch.zeros(1200, 16, 16, dtype=torch.long)
    for i in range(1200):
        mask[i][x[i, int(colour[i])] > 0.5] = int(colour[i]) + 1
    m = bf.BitsformerForImageSegmentation(config(num_labels=3))
    fit(m, bf.TensorDataset(pixel_values=x[200:], labels=mask[200:]))
    with torch.no_grad():
        pred = m(x[:200]).logits.argmax(1)
    inter = ((pred > 0) & (pred == mask[:200])).sum()
    union = ((pred > 0) | (mask[:200] > 0)).sum()
    return "foreground intersection over union", float(inter / union)


def detection(rng):
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1700, 3, 16, 16, generator=g) * 0.1
    boxes = torch.zeros(1700, 1, 5)
    for i in range(1700):
        colour = int(torch.randint(0, 2, (1,), generator=g))
        r, c = torch.randint(0, 11, (2,), generator=g).tolist()
        x[i, colour, r:r + 5, c:c + 5] += 1
        boxes[i, 0] = torch.tensor([colour, (c + 2.5) / 16, (r + 2.5) / 16, 5 / 16, 5 / 16])
    m = bf.BitsformerForObjectDetection(config(num_labels=2))
    fit(m, bf.TensorDataset(pixel_values=x[200:], labels=boxes[200:]), steps=900)
    from bitsformer.vision.dense import box_iou

    right = 0
    for i, found in enumerate(m.detect(x[:200])):
        cls, cx, cy, w, h = boxes[i, 0].tolist()
        truth = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        right += len(found) == 1 and found[0]["label"] == int(cls) and box_iou(found[0]["box"], truth) >= 0.5
    return "one box, right class, IoU >= 0.5", right / 200


def text_to_speech(rng):
    """Each letter a..d is a different tone."""
    def wave(text):
        t = torch.arange(128).float()
        return torch.cat([torch.sin(6.2831 * (1 + 2 * "abcd".index(ch)) * t / 64) for ch in text])

    texts = [word(rng, 6, "abcd") for _ in range(1200)]
    x = torch.tensor([list(t.encode()) for t in texts])
    y = torch.stack([wave(t) for t in texts])
    m = bf.BitsformerForTextToSpeech(config(audio_frame_size=64, frames_per_byte=2))
    fit(m, bf.TensorDataset(input_ids=x[100:], labels=y[100:]), steps=600, lr=3e-3)
    with torch.no_grad():
        error = (m(x[:100]).logits - y[:100]).pow(2).mean()
    return "variance of unseen waveforms explained", float(1 - error / y[:100].var())


def forecasting(rng):
    g = torch.Generator().manual_seed(3)
    n = 2200
    phase = torch.rand(n, 1, generator=g) * 6.28
    period = torch.randint(8, 20, (n, 1), generator=g).float()
    t = torch.arange(80).float()[None]
    series = (torch.sin(6.2831 * t / period + phase) * 3 + 10)[..., None]
    past, future = series[:, :64], series[:, 64:]
    m = bf.BitsformerForTimeSeriesForecasting(config(series_patch=8, horizon=16))
    fit(m, bf.TensorDataset(past_values=past[200:], labels=future[200:]), steps=800)
    with torch.no_grad():
        error = (m(past[:200]).logits - future[:200]).abs().mean()
        naive = (past[:200, -1:] - future[:200]).abs().mean()
    return f"mean error (repeating the last value: {naive:.2f})", float(error)


def tabular(rng):
    g = torch.Generator().manual_seed(4)
    x = torch.randn(3000, 4, generator=g)
    y = ((x[:, 0] * x[:, 1] + x[:, 2]) > 0).long()
    m = bf.BitsformerForTabular(config(state_dim=4))
    fit(m, bf.TensorDataset(features=x[500:], labels=y[500:]), steps=600)
    with torch.no_grad():
        return "accuracy (interaction of columns)", float((m(x[:500]).logits.argmax(-1) == y[:500]).float().mean())


def decision(rng):
    """Offline data: the right action is the index of the largest state value."""
    g = torch.Generator().manual_seed(5)
    states = torch.randn(2200, 6, 3, generator=g)
    actions = states.argmax(-1)
    returns = torch.arange(6, 0, -1).float().repeat(2200, 1) / 6
    m = bf.BitsformerForDecision(config(state_dim=3, num_labels=3))
    fit(m, bf.TensorDataset(returns=returns[200:], states=states[200:], actions=actions[200:],
                            labels=actions[200:]))
    with torch.no_grad():
        pred = m(returns[:200], states[:200], actions[:200]).logits.argmax(-1)
    return "action accuracy", float((pred == actions[:200]).float().mean())


def image_generation(rng):
    """4x4 one-channel images written byte by byte from a caption (memorising two patterns)."""
    shapes = {"top": slice(0, 8), "bottom": slice(8, 16)}
    records = []
    for name, where in shapes.items():
        flat = torch.zeros(16, dtype=torch.uint8)
        flat[where] = 255
        records.append((name, flat.tolist()))
    m = bf.create("nano", patcher_type="fixed", fixed_patch_len=2)
    fit(m, bf.TaskDataset(records * 16, bf.ByteMediaCollator()))
    right = sum(bf.generate_bytes(m, name, 16) == data for name, data in records)
    return "training patterns reproduced (memorisation only)", right / len(records)


def composed_fusion(rng):
    """Image + text -> yes/no: does the word name the colour of the square? Neither input is enough alone."""
    g = torch.Generator().manual_seed(6)
    x, _, colour = squares(3000, g)
    said = torch.randint(0, 2, (3000,), generator=g)
    names = ["red", "green"]
    text = torch.tensor([list(names[int(i)].ljust(5).encode()) for i in said])
    y = (said == colour).long()
    m = bf.build_model(["image", "text"], "classification", num_labels=2, image_size=16, image_patch_size=4,
                       patcher_type="fixed", fixed_patch_len=2)
    fit(m, bf.TensorDataset(image=x[500:], text=text[500:], labels=y[500:]), steps=900)
    with torch.no_grad():
        pred = m(image=x[:500], text=text[:500]).logits.argmax(-1)
    return "accuracy (chance 0.50)", float((pred == y[:500]).float().mean())


ALL = {f.__name__: f for f in (composed_fusion, moe, chat_and_lora, vision_chat, segmentation, detection, text_to_speech,
                               forecasting, tabular, decision, image_generation)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        torch.manual_seed(0)
        metric, value = ALL[name](random.Random(0))
        print(f"{name:18s} {metric}: {value:.2f}", flush=True)
