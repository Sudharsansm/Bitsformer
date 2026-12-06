"""The framework itself: layering, composing models from blocks, and the developer tools."""
import ast
import json
import pathlib
import threading
import urllib.error
import urllib.request

import pytest
import torch
import torch.nn as nn
from conftest import ids

import bitsformer as bf
from bitsformer.cli import main
from bitsformer.deploy.server import make_server

ROOT = pathlib.Path(bf.__file__).parent
FOUNDATION = {"core", "attention", "patch", "memory", "encoder", "decoder"}
PACKAGES = FOUNDATION | {"vision", "audio", "multimodal", "models", "training", "inference", "evaluation", "deploy"}

SMALL = dict(image_size=16, image_patch_size=4, audio_frame_size=32, series_patch=4, state_dim=4,
             entropy_threshold=5.56, attention_window=4)


def example(kind, batch=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"text": lambda: ids(20, batch, seed), "image": lambda: torch.randn(batch, 3, 16, 16, generator=g),
            "video": lambda: torch.randn(batch, 2, 3, 16, 16, generator=g),
            "audio": lambda: torch.randn(batch, 200, generator=g),
            "series": lambda: torch.randn(batch, 12, 1, generator=g),
            "table": lambda: torch.randn(batch, 4, generator=g)}[kind]()


def test_modules_exist_and_foundation_does_not_depend_on_upper_layers():
    assert all((ROOT / p / "__init__.py").exists() for p in PACKAGES)
    offenders = []
    for package in FOUNDATION:
        for path in (ROOT / package).glob("*.py"):
            for node in ast.parse(path.read_text()).body:          # module-level imports only
                if isinstance(node, ast.ImportFrom) and node.level == 2 and node.module:
                    if node.module.split(".")[0] not in FOUNDATION:
                        offenders.append(f"{package}/{path.name} -> {node.module}")
    assert not offenders, offenders


@pytest.mark.parametrize("kind", ["text", "image", "video", "audio", "series", "table"])
def test_every_encoder_with_a_head(kind):
    model = bf.build_model(kind, "classification", num_labels=3, **SMALL)
    out = model(**{kind: example(kind)}, labels=torch.tensor([0, 2]))
    assert out.logits.shape == (2, 3)
    out.loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoders[kind].parameters())


@pytest.mark.parametrize("output", ["classification", "embedding", "vector", "text"])
def test_every_head_with_fused_inputs(output, tmp_path):
    torch.manual_seed(0)
    model = bf.build_model(["image", "text"], output, horizon=3, **SMALL).eval()
    inputs = {"image": example("image"), "text": example("text")}
    extra = bf.caption_batch(["ab", "c"]) if output == "text" else {}
    labels = extra.pop("labels", None)
    with torch.no_grad():
        out = model(**inputs, **extra, labels=labels)
        model.save_pretrained(tmp_path)
        again = bf.load(str(tmp_path))
        assert type(again) is bf.ComposedModel
        assert torch.allclose(again(**inputs, **extra).logits, out.logits)


def test_fusion_uses_every_input_and_allows_missing_ones():
    torch.manual_seed(0)
    model = bf.build_model(["image", "audio", "text"], "classification", **SMALL).eval()
    base = {"image": example("image"), "audio": example("audio"), "text": example("text")}
    with torch.no_grad():
        first = model(**base).logits
        for name in base:
            changed = {**base, name: example(name, seed=9)}
            assert not torch.allclose(first, model(**changed).logits), name
        assert model(image=base["image"]).logits.shape == first.shape
    with pytest.raises(ValueError):
        model(video=example("video"))
    with pytest.raises(ValueError):
        model()
    with pytest.raises(ValueError):
        model(image=example("image", 2), text=example("text", 3))


def test_padded_text_in_a_composed_model():
    model = bf.build_model("text", "classification", **SMALL).double().eval()
    short = ids(15)
    padded = torch.cat([short, torch.full((1, 10), 256)], 1)
    with torch.no_grad():
        assert torch.allclose(model(text=short).logits, model(text=padded).logits, atol=1e-8)


def test_composed_text_output_generates():
    model = bf.build_model("audio", "text", **SMALL)
    assert isinstance(model.generate(max_new_bytes=3, audio=example("audio", 1), prompt="q"), str)
    with pytest.raises(TypeError):
        bf.build_model("audio", "classification", **SMALL).generate(audio=example("audio", 1))


class CountInput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = nn.Embedding(10, config.hidden_size)

    def forward(self, values):
        return self.embed(values), torch.ones(values.shape, dtype=torch.bool)


def test_register_your_own_blocks(tmp_path):
    if "counts" not in bf.ENCODERS:
        bf.register_encoder("counts", CountInput)
    model = bf.build_model("counts", "classification")
    assert model(counts=torch.tensor([[1, 2, 3]])).logits.shape == (1, 2)
    model.save_pretrained(tmp_path)
    assert bf.load(str(tmp_path)).config.modalities == ["counts"]
    with pytest.raises(ValueError, match="already registered"):
        bf.register_encoder("counts", nn.Identity)
    with pytest.raises(ValueError, match="unknown encoder"):
        bf.build_model("smell", "classification")
    with pytest.raises(ValueError, match="unknown head"):
        bf.build_model("text", "teleport")


def test_composed_model_trains_with_the_trainer(tmp_path):
    torch.manual_seed(0)
    x = torch.randn(64, 4)
    data = bf.TensorDataset(table=x, labels=(x[:, 0] > 0).long())
    model = bf.build_model("table", "classification", state_dim=4)
    args = bf.TrainingArguments(output_dir=str(tmp_path), max_steps=30, batch_size=16, learning_rate=3e-3,
                                warmup_steps=3, logging_steps=5)
    history = bf.Trainer(model, args, data, data).train()["history"]
    assert history[-1]["loss"] < history[0]["loss"]


@pytest.mark.parametrize("kind", ["image", "audio", "table", "series"])
def test_export_gives_the_same_numbers(kind, tmp_path):
    torch.manual_seed(0)
    model = bf.build_model(kind, "classification", **SMALL).eval()
    x = example(kind, 1)
    bf.export_model(model, str(tmp_path / "m.pt2"), **{kind: x})
    program = torch.export.load(str(tmp_path / "m.pt2")).module()
    other = example(kind, 1, seed=5)
    with torch.no_grad():
        for value in (x, other):
            assert torch.allclose(program(value), model(**{kind: value}).logits, atol=1e-5)


def test_export_refuses_text():
    with pytest.raises(ValueError):
        bf.export_model(bf.build_model("text", "classification"), text=ids(5))


def test_conversion(tmp_path):
    model = bf.create("nano")
    model.save_pretrained(tmp_path / "a")
    info = bf.convert_precision(str(tmp_path / "a"), str(tmp_path / "half"), "fp16")
    assert info["bytes_after"] < 0.6 * info["bytes_before"]
    x = ids(30)
    with torch.no_grad():
        assert torch.allclose(bf.load(str(tmp_path / "half"))(x).logits, model.eval()(x).logits, atol=0.05)
    bf.to_pytorch(str(tmp_path / "a"), str(tmp_path / "m.pt"))
    bf.from_pytorch(str(tmp_path / "m.pt"), str(tmp_path / "b"))
    with torch.no_grad():
        assert torch.equal(bf.load(str(tmp_path / "b"))(x).logits, model(x).logits)
    with pytest.raises(ValueError):
        bf.convert_precision(str(tmp_path / "a"), str(tmp_path / "a"))


def test_server():
    server = make_server("text-generation", bf.create("nano"), port=0)
    assert server.server_address[0] == "127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"

    def post(body, kind="application/json"):
        request = urllib.request.Request(url + "/predict", data=body, headers={"Content-Type": kind})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=30) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    try:
        code, reply = post(json.dumps({"inputs": "hi", "parameters": {"max_new_bytes": 3}}).encode())
        assert code == 200 and reply["output"][0]["generated_text"].startswith("hi")
        assert post(b"{}")[0] == 400
        assert post(b'{"inputs": "x"}', "text/plain")[0] == 415
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(ValueError):
        make_server("image-classification", bf.create("nano"))


def test_command_line_blocks_and_convert(tmp_path, capsys):
    bf.create("nano").save_pretrained(tmp_path / "a")
    main(["blocks"])
    main(["convert", "--model", str(tmp_path / "a"), "--output-dir", str(tmp_path / "b")])
    out = capsys.readouterr().out
    assert "encoders" in out and "bytes_after" in out
