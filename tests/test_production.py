"""Server protections, checkpoint safety, sizes and the huge-model guard."""
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest
import torch

import bitsformer as bf
from bitsformer.deploy.server import make_server


def _model():
    torch.manual_seed(0)
    return bf.create("nano", patcher_type="fixed")


def _start(task="text-generation", model=None, **options):
    server = make_server(task, model or _model(), port=0, **options)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _stop(server):
    server.shutdown()
    server.server_close()


def _call(url, body=None, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=60) as reply:
            return reply.status, reply.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def test_public_address_needs_a_key(monkeypatch):
    monkeypatch.delenv("BITSFORMER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="without an API key"):
        make_server("text-generation", _model(), host="0.0.0.0", port=0)
    make_server("text-generation", _model(), host="0.0.0.0", port=0, api_key="k").server_close()


@pytest.fixture(scope="module")
def guarded():
    server, url = _start(max_input_bytes=50, api_key="k")
    yield url
    _stop(server)


@pytest.mark.parametrize("path,body,code", [
    ("/v1/completions", {"prompt": "a" * 51}, 413),
    ("/predict", {"inputs": "a" * 51}, 413),
    ("/predict", {"inputs": "a", "parameters": {"banned": []}}, 400),
    ("/predict", {"inputs": "a", "parameters": {"max_new_bytes": "9"}}, 400),
    ("/v1/completions", b'{"prompt": "a", "temperature": NaN}', 400),
    ("/v1/completions", {"prompt": "a", "top_p": 7}, 400),
    ("/v1/completions", {"prompt": "a", "seed": 10 ** 30}, 400),
    ("/v1/completions", b"not json", 400),
    ("/v1/completions", b"[" * 100_000, 400),
    ("/predict", [1, 2], 400),
])
def test_bad_requests_are_refused(guarded, path, body, code):
    assert _call(guarded + path, body, "k")[0] == code


def test_health_ready_and_metrics(guarded):
    assert _call(guarded + "/health")[0] == 200
    assert _call(guarded + "/ready")[0] == 200
    assert _call(guarded + "/metrics")[0] == 401
    assert _call(guarded + "/predict", {"inputs": "hi", "parameters": {"max_new_bytes": 3}}, "k")[0] == 200
    assert _call(guarded + "/v1/completions", {"prompt": "hi", "max_tokens": 3}, "k")[0] == 200
    code, text = _call(guarded + "/metrics", key="k")
    assert code == 200 and 'bitsformer_responses_total{code="200"}' in text
    assert "bitsformer_requests_in_progress 0" in text


def test_full_queue_answers_503_and_internal_errors_stay_private(monkeypatch):
    import bitsformer.deploy.server as module

    release, entered = threading.Event(), threading.Event()

    def slow(*args, info=None, **kwargs):
        entered.set()
        release.wait(30)
        info.update(new_bytes=0, finish_reason="stop")
        yield ""

    monkeypatch.setattr(module, "stream", slow)
    server, url = _start(max_queue=1)
    try:
        first = threading.Thread(target=_call, args=(url + "/v1/completions", {"prompt": "a"}))
        first.start()
        assert entered.wait(30)
        assert _call(url + "/v1/completions", {"prompt": "a"})[0] == 503
        release.set()
        first.join(30)

        def broken(*args, **kwargs):
            raise RuntimeError("secret detail")
            yield

        monkeypatch.setattr(module, "stream", broken)
        code, text = _call(url + "/v1/completions", {"prompt": "a"})
        assert code == 500 and "secret" not in text
        assert _call(url + "/v1/completions", {"prompt": "a"})[0] == 500      # the slot was given back
    finally:
        release.set()
        _stop(server)


@pytest.mark.skipif(os.name != "posix", reason="needs POSIX signals")
def test_command_line_server_stops_cleanly_on_sigterm(tmp_path):
    _model().save_pretrained(str(tmp_path / "m"))
    source = os.path.dirname(os.path.dirname(os.path.abspath(bf.__file__)))
    env = {**os.environ, "PYTHONPATH": source + os.pathsep + os.environ.get("PYTHONPATH", "")}
    process = subprocess.Popen([sys.executable, "-m", "bitsformer", "serve", "--model", str(tmp_path / "m"),
                                "--port", "0"], env=env, stderr=subprocess.PIPE, text=True)
    try:
        line = ""
        while "serving" not in line:
            line = process.stderr.readline()
            assert line, "the server did not start"
        process.send_signal(signal.SIGTERM)
        assert process.wait(30) == 0
    finally:
        process.kill()


def test_checkpoints_are_replaced_whole_logged_and_found(tmp_path):
    data = bf.ByteDataset(["the sun is hot. " * 60], 32)
    args = bf.TrainingArguments(output_dir=str(tmp_path), max_steps=4, batch_size=2, seq_len=32, device="cpu",
                                warmup_steps=1, logging_steps=2, save_steps=2)
    trainer = bf.Trainer(_model(), args, data)
    trainer.log = lambda entry: None
    trainer.train()
    trainer.save(str(tmp_path / "final"))                               # again, over an existing one
    names = set(os.listdir(tmp_path))
    assert {"checkpoint-2", "checkpoint-4", "final", "log.jsonl"} <= names
    assert not [n for n in names if n.endswith((".partial", ".previous"))]
    steps = [json.loads(line)["step"] for line in open(tmp_path / "log.jsonl")]
    assert steps == [2, 4]
    assert trainer.latest_checkpoint() == str(tmp_path / "checkpoint-4")


def test_sizes_guard_and_replace():
    rows = {r["size"]: r["parameters"] for r in bf.size_table()}
    assert 4.5e12 < rows["5t"] < 5.5e12 and 9e12 < rows["10t"] < 11e12
    assert next(bf.create("1t", device="meta").parameters()).is_meta
    with pytest.raises(MemoryError):
        bf.create("xl")
    assert next(bf.create("nano", dtype=torch.bfloat16).parameters()).dtype == torch.bfloat16
    config = bf.get_config("nano")
    assert config.replace(attention_window=8).attention_window == 8 and config.attention_window == 16
    assert bf.create("nano-ngram")(torch.randint(0, 256, (1, 20))).logits.shape == (1, 20, 260)


@pytest.mark.parametrize("name", ["nano", "dense-nano"])
def test_right_padding_adds_no_loss(name):
    torch.manual_seed(0)
    model = bf.create(name).eval()
    x = torch.randint(0, 256, (1, 20))
    padded = torch.cat([x, torch.full((1, 6), bf.PAD_ID)], 1)
    mask = (padded != bf.PAD_ID).long()
    with torch.no_grad():
        a = model(x, labels=x).loss
        b = model(padded, labels=padded, attention_mask=mask).loss
    assert torch.allclose(a, b, atol=1e-5)
    with pytest.raises(ValueError, match="right"):
        model(padded, attention_mask=mask.flip(1))
