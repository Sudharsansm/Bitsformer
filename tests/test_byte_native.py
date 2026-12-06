"""Every kind of data through the paper's byte architecture, and the Transformers-style Auto names."""
import math

import pytest
import torch

import bitsformer as bf


def _gen(seed=1):
    return torch.Generator().manual_seed(seed)


def test_codecs_round_trip():
    img = torch.randint(0, 256, (3, 4, 5), dtype=torch.uint8)
    values, meta = bf.to_bytes("image", img)
    assert len(values) == 60 and torch.equal(bf.from_bytes("image", values, meta["shape"]), img)
    assert torch.equal(bf.from_bytes("image", bf.to_bytes("image", img[0])[0], [1, 4, 5]), img[0:1])
    video = torch.randint(0, 256, (2, 1, 3, 3), dtype=torch.uint8)
    v, m = bf.to_bytes("video", video)
    assert torch.equal(bf.from_bytes("video", v, m["shape"]), video)
    wave = torch.sin(torch.arange(100) / 5)
    assert (bf.from_bytes("audio", bf.to_bytes("audio", wave)[0]) - wave).abs().max() < 0.05
    series = torch.tensor([10.0, 12.0, 11.0, 15.0, 13.0])
    s, stats = bf.to_bytes("series", series)
    assert (bf.from_bytes("series", s, stats=stats).flatten() - series).abs().max() < 0.1
    with pytest.raises(ValueError):
        bf.to_bytes("image", torch.zeros(2, 2, 2, 2))
    with pytest.raises(ValueError, match="statistics"):
        bf.to_bytes("table", [1.0, 2.0])


def test_wrong_use_is_refused():
    with pytest.raises(ValueError, match="works on"):
        bf.ByteBitsformer("forecast", "image")
    with pytest.raises(ValueError, match="unknown task"):
        bf.ByteBitsformer("detect", "image")
    with pytest.raises(RuntimeError, match="learn"):
        bf.ByteBitsformer("classify", "audio", device="cpu").ask([0.0] * 8)


def test_images_classify_save_load_and_follow_the_paper(tmp_path):
    g = _gen()

    def img(c):
        x = torch.rand(1, 8, 8, generator=g) * 0.2
        x[:, :, :4] += 0.7 if c == 0 else 0
        x[:, :4, :] += 0.7 if c == 1 else 0
        return x.clamp(0, 1)

    names = ["left", "top"]
    ys = [i % 2 for i in range(64)]
    ai = bf.ByteBitsformer("classify", "image", device="cpu").learn(
        (torch.stack([img(y) for y in ys]), [names[y] for y in ys]), steps=250, quiet=True)
    test = (torch.stack([img(i % 2) for i in range(20)]), [names[i % 2] for i in range(20)])
    assert ai.test(test)["right"] >= 0.75
    assert bf.architecture_report(ai.model)["level"] == "byte encoder"
    ai.save(str(tmp_path))
    assert bf.ByteBitsformer.load(str(tmp_path), "cpu").test(test) == ai.test(test)


def test_caption_make_and_forecast_use_the_paper_decoder():
    g = _gen(2)

    def img(c):
        return (torch.rand(1, 6, 6, generator=g) * 0.1 + (0.8 if c == 0 else 0)).clamp(0, 1)

    ys = [i % 2 for i in range(40)]
    words = ["bright", "dark"]
    cap = bf.ByteBitsformer("describe", "image", device="cpu").learn(
        (torch.stack([img(y) for y in ys]), [words[1 - y] for y in ys]), steps=500, quiet=True)
    assert cap.test((torch.stack([img(i % 2) for i in range(10)]), [words[1 - i % 2] for i in range(10)]))["right"] == 1.0
    assert bf.architecture_report(cap.model)["level"] == "paper decoder"

    waves = {"low": torch.sin(torch.arange(32) / 32 * 2 * math.pi * 2),
             "high": torch.sin(torch.arange(32) / 32 * 2 * math.pi * 6)}
    make = bf.ByteBitsformer("make", "audio", device="cpu").learn(
        (list(waves) * 20, list(waves.values()) * 20), steps=500, quiet=True)
    assert make.test((list(waves), list(waves.values())))["average_error"] < 0.1

    series = [math.sin(i / 3) + 0.3 * math.sin(i / 7) for i in range(400)]
    fc = bf.ByteBitsformer("forecast", "series", device="cpu").learn(series[:300], steps=500, quiet=True)
    ahead = fc.info["ahead"]
    repeat_last = sum(abs(series[300 + j] - series[299]) for j in range(ahead)) / ahead
    assert fc.test(series[300:])["average_error"] < repeat_last


def test_segment_and_adaptive_patches():
    g = _gen(3)

    def sample():
        x = torch.rand(1, 6, 6, generator=g) * 0.2
        m = torch.zeros(6, 6, dtype=torch.long)
        r, c = torch.randint(0, 3, (2,), generator=g).tolist()
        x[:, r:r + 3, c:c + 3] += 0.7
        m[r:r + 3, c:c + 3] = 1
        return x.clamp(0, 1), m

    d = [sample() for _ in range(80)]
    ai = bf.ByteBitsformer("segment", "image", device="cpu").learn(
        (torch.stack([a for a, _ in d]), [m for _, m in d]), steps=400, quiet=True)
    t = [sample() for _ in range(10)]
    assert ai.test((torch.stack([a for a, _ in t]), [m for _, m in t]))["right"] > 0.9

    ys = [i % 2 for i in range(40)]
    waves = [torch.sin(torch.arange(48) / (3 if y == 0 else 8)) for y in ys]
    adaptive = bf.ByteBitsformer("classify", "audio", patches="adaptive", device="cpu").learn(
        (waves, [str(y) for y in ys]), steps=150, quiet=True)
    assert adaptive.model.config.patcher_type == "entropy" and adaptive.test((waves[:10], [str(y) for y in ys[:10]]))["right"] >= 0.8


def test_transformers_style_auto_classes(tmp_path):
    cls = bf.AutoModelForSequenceClassification.from_config(bf.get_config("nano", num_labels=3))
    cls.save_pretrained(str(tmp_path / "c"))
    assert type(bf.AutoModelForSequenceClassification.from_pretrained(str(tmp_path / "c"))).__name__ == \
        "BitsformerForSequenceClassification"
    with pytest.raises(ValueError, match="holds a"):
        bf.AutoModelForSeq2SeqLM.from_pretrained(str(tmp_path / "c"))
    assert isinstance(bf.AutoTokenizer.from_pretrained(str(tmp_path / "c")), bf.ByteTokenizer)
    assert bf.AutoModelForCausalLM is bf.AutoLM
