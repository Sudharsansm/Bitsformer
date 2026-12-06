"""Train every model type on a tiny made-up task and score it on examples it has not seen.

    python examples/all_model_types.py                 # all types
    python examples/all_model_types.py image qa        # some of them

The tasks are deliberately easy. A good score shows the wiring learns, not real-world quality.
"""
import contextlib
import io
import random
import sys
import tempfile

import torch

import bitsformer as bf

STEPS = 300


def config(**kw):
    base = dict(patcher_type="fixed", fixed_patch_len=2, image_size=16, image_patch_size=4,
                audio_frame_size=64)
    return bf.get_config("nano", **{**base, **kw})


def fit(model, data, steps=STEPS, lr=1e-3, trainer=bf.Trainer, **extra):
    args = bf.TrainingArguments(output_dir=tempfile.mkdtemp(), max_steps=steps, batch_size=32,
                                learning_rate=lr, warmup_steps=steps // 10, logging_steps=10 ** 9)
    with contextlib.redirect_stdout(io.StringIO()):
        trainer(model, args, data, **extra).train()
    return model.eval()


def word(rng, n, letters="abcdefghijklmnopqrstuvwxyz"):
    return "".join(rng.choice(letters) for _ in range(n))


def split(records):
    return records[200:], records[:200]


@torch.no_grad()
def run_batches(model, data, collator, score):
    right = total = 0
    for i in range(0, len(data), 50):
        batch = collator(data[i:i + 50])
        r, t = score(model(**batch), batch)
        right, total = right + r, total + t
    return right / total


# ------------------------------------------------------------------ text
def sequence_classification(rng):
    words = {"pos": ["good", "great", "fine"], "neg": ["bad", "awful", "poor"]}
    rows = []
    for _ in range(2200):
        label = rng.choice(["neg", "pos"])
        rows.append({"text": f"{word(rng, 4)} {rng.choice(words[label])} {word(rng, 4)}", "label": label})
    train, test = split(rows)
    collate = bf.ClassificationCollator(["neg", "pos"])
    m = bf.BitsformerForSequenceClassification(config(label_names=["neg", "pos"]))
    fit(m, bf.TaskDataset(train, collate))
    return "accuracy", run_batches(m, test, collate,
                                   lambda o, b: (int((o.logits.argmax(-1) == b["labels"]).sum()), len(b["labels"])))


def token_classification(rng):
    rows = []
    for _ in range(2200):
        a, n, b = word(rng, rng.randint(2, 6)), word(rng, rng.randint(2, 5), "0123456789"), word(rng, 4)
        start = len(a) + 1
        rows.append({"text": f"{a} {n} {b}", "spans": [[start, start + len(n), "NUM"]]})
    train, test = split(rows)
    collate = bf.TokenClassificationCollator(["O", "NUM"])
    m = bf.BitsformerForTokenClassification(config(label_names=["O", "NUM"]))
    fit(m, bf.TaskDataset(train, collate))

    def score(o, b):
        valid = b["labels"] != -100
        return int((o.logits.argmax(-1)[valid] == b["labels"][valid]).sum()), int(valid.sum())

    return "byte accuracy", run_batches(m, test, collate, score)


def qa(rng):
    rows = []
    for _ in range(2200):
        name, head = word(rng, rng.randint(3, 6)).upper(), word(rng, rng.randint(2, 8))
        context = f"{head} name:{name}. {word(rng, 4)}"
        rows.append({"question": "name?", "context": context, "answer": name,
                     "answer_start": context.index(name)})
    train, test = split(rows)
    collate = bf.QuestionAnsweringCollator()
    m = bf.BitsformerForQuestionAnswering(config())
    fit(m, bf.TaskDataset(train, collate))
    return "exact span", run_batches(m, test, collate, lambda o, b: (int(
        ((o.start_logits.argmax(-1) == b["start_positions"]) & (o.end_logits.argmax(-1) == b["end_positions"])).sum()),
        len(b["start_positions"])))


def multiple_choice(rng):
    rows = []
    for _ in range(2200):
        choices = [word(rng, 5, "bcdfgklmnprst") for _ in range(3)]
        label = rng.randrange(3)
        choices[label] = word(rng, 5, "aeiou")
        rows.append({"question": "vowels?", "choices": choices, "label": label})
    train, test = split(rows)
    collate = bf.MultipleChoiceCollator()
    m = bf.BitsformerForMultipleChoice(config())
    fit(m, bf.TaskDataset(train, collate))
    return "accuracy", run_batches(m, test, collate,
                                   lambda o, b: (int((o.logits.argmax(-1) == b["labels"]).sum()), len(b["labels"])))


def masked_lm(rng):
    def line():
        unit = word(rng, 3, "abcd")
        return {"text": unit * 6}

    rows = [line() for _ in range(2200)]
    train, test = split(rows)
    m = bf.BitsformerForMaskedLM(config())
    fit(m, bf.TaskDataset(train, bf.MaskedLMCollator()), steps=600)

    def score(o, b):
        valid = b["labels"] != -100
        return int((o.logits.argmax(-1)[valid] == b["labels"][valid]).sum()), int(valid.sum())

    return "hidden-byte accuracy", run_batches(m, test, bf.MaskedLMCollator(seed=1), score)


def sentence_embedding(rng):
    topics = [["cat", "dog", "cow"], ["red", "blue", "pink"], ["one", "two", "six"], ["sun", "rain", "snow"]]
    sentence = lambda t: f"{word(rng, 3)} {rng.choice(topics[t])} {word(rng, 3)}"
    rows = [{"anchor": sentence(t), "positive": sentence(t)} for t in (rng.randrange(4) for _ in range(2000))]
    m = bf.BitsformerForSentenceEmbedding(config())
    fit(m, bf.TaskDataset(rows, bf.EmbeddingCollator()))
    embed = bf.pipeline("feature-extraction", m)
    refs = [(t, embed(sentence(t))) for t in range(4) for _ in range(10)]
    right = 0
    for i in range(200):
        t = i % 4
        e = embed(sentence(t))
        right += max(refs, key=lambda r: float(e @ r[1]))[0] == t
    return "nearest neighbour has same topic", right / 200


def preference(rng):
    torch.manual_seed(0)
    m = bf.create("nano", patcher_type="fixed", fixed_patch_len=2)
    rows = [{"prompt": f"{word(rng, 3)}: ", "chosen": "yes", "rejected": "no"} for _ in range(500)]
    collate = bf.PreferenceCollator()

    @torch.no_grad()
    def prefers():
        from bitsformer.training.preference import answer_log_prob
        m.eval()
        wins = 0
        for r in rows[:100]:
            b = collate([r])
            s = {k: answer_log_prob(m(b[f"{k}_ids"]).logits, b[f"{k}_ids"], b[f"{k}_mask"])
                 / b[f"{k}_mask"].sum() for k in ("chosen", "rejected")}
            wins += float(s["chosen"]) > float(s["rejected"])
        return wins / 100

    before = prefers()
    fit(m, bf.TaskDataset(rows[100:], collate), steps=60, lr=3e-4, trainer=bf.DPOTrainer, beta=0.5)
    return f"prefers chosen answer (was {before:.2f})", prefers()


# ------------------------------------------------------------------ media
def squares(n, g):
    """Noisy 16x16 images with a bright square in one of four corners, in red or green."""
    x = torch.randn(n, 3, 16, 16, generator=g) * 0.1
    corner = torch.randint(0, 4, (n,), generator=g)
    colour = torch.randint(0, 2, (n,), generator=g)
    for i in range(n):
        r, c = divmod(int(corner[i]), 2)
        r0 = r * 8 + int(torch.randint(0, 3, (1,), generator=g))
        c0 = c * 8 + int(torch.randint(0, 3, (1,), generator=g))
        x[i, int(colour[i]), r0:r0 + 5, c0:c0 + 5] += 1
    return x, corner, colour


def clips(n, g):
    """A bright column that moves left or right over 4 frames."""
    x = torch.randn(n, 4, 3, 16, 16, generator=g) * 0.1
    label = torch.randint(0, 2, (n,), generator=g)
    for i in range(n):
        first = int(torch.randint(0, 4, (1,), generator=g)) * 4
        for f in range(4):
            at = (first + (4 if label[i] else -4) * f) % 16
            x[i, f, :, :, at:at + 4] += 1
    return x, label


def tones(n, g, count=1):
    """Waveforms made of ``count`` tones in a row, each one of four pitches, with noise."""
    digits = torch.randint(0, 4, (n, count), generator=g)
    t = torch.arange(256).float()
    freq = torch.tensor([3.0, 7.0, 13.0, 23.0])[digits]
    phase = torch.rand(n, count, 1, generator=g) * 6.28
    wave = torch.sin(6.2831 * freq[..., None] * t / 256 + phase).reshape(n, -1)
    return wave + torch.randn(wave.shape, generator=g) * 0.2, digits


def classify_media(cls, key, make, rng, **kw):
    g = torch.Generator().manual_seed(rng.randrange(10 ** 6))
    x, y = make(1200, g)
    m = cls(config(**kw))
    fit(m, bf.TensorDataset(**{key: x[200:], "labels": y[200:]}), steps=STEPS)
    with torch.no_grad():
        return "accuracy", float((m(x[:200]).logits.argmax(-1) == y[:200]).float().mean())


def image(rng):
    return classify_media(bf.BitsformerForImageClassification, "pixel_values", lambda n, g: squares(n, g)[:2],
                          rng, num_labels=4)


def video(rng):
    return classify_media(bf.BitsformerForVideoClassification, "pixel_values", clips, rng, num_labels=2)


def audio(rng):
    def make(n, g):
        x, d = tones(n, g)
        return x, d[:, 0]

    return classify_media(bf.BitsformerForAudioClassification, "input_values", make, rng, num_labels=4)


def media_to_text(cls, key, values, texts, steps=500):
    test_n = 100
    m = cls(config())

    class Data:
        def batch(self, size, generator=None, seq_len=None):
            i = torch.randint(test_n, len(texts), (size,), generator=generator)
            return {key: values[i], **bf.caption_batch([texts[j] for j in i.tolist()])}

    fit(m, Data(), steps=steps, lr=1e-3)          # 2e-3 was unstable for video-to-text
    tok = bf.ByteTokenizer()
    right = sum(tok.decode(m.generate(values[i:i + 1], max_new_bytes=16)[0]) == texts[i] for i in range(test_n))
    return "exact caption", right / test_n


def image_to_text(rng):
    g = torch.Generator().manual_seed(1)
    x, corner, colour = squares(1100, g)
    names = ["top left", "top right", "low left", "low right"]
    texts = [f"{['red', 'green'][int(c)]} {names[int(p)]}" for p, c in zip(corner, colour)]
    return media_to_text(bf.BitsformerForImageToText, "pixel_values", x, texts)


def video_to_text(rng):
    x, y = clips(1100, torch.Generator().manual_seed(2))
    return media_to_text(bf.BitsformerForVideoToText, "pixel_values", x, [["left", "right"][int(i)] for i in y])


def speech_to_text(rng):
    x, d = tones(2100, torch.Generator().manual_seed(3), count=3)
    return media_to_text(bf.BitsformerForSpeechToText, "input_values", x,
                         ["".join(str(int(i)) for i in row) for row in d], steps=800)


ALL = {f.__name__: f for f in (sequence_classification, token_classification, qa, multiple_choice, masked_lm,
                               sentence_embedding, preference, image, video, audio, image_to_text,
                               video_to_text, speech_to_text)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        torch.manual_seed(0)
        metric, value = ALL[name](random.Random(0))
        print(f"{name:26s} {metric}: {value:.2f}", flush=True)
