"""DeepSpeed, FSDP, Hugging Face Transformers and the OpenAI-style server. Skipped if a tool is missing."""
import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request

import pytest
import torch

import bitsformer as bf
from bitsformer.deploy.server import make_server

WORKER = """
import sys, torch, bitsformer as bf
torch.set_num_threads(1); torch.manual_seed(0)
strategy, stage, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
model = bf.create("nano", patcher_type="fixed", num_experts=4, experts_per_token=1)
data = bf.ByteDataset(["the sun is hot. the sea is wet. " * 40], 32)
args = bf.TrainingArguments(output_dir=out, max_steps=8, batch_size=4, seq_len=32, warmup_steps=2, logging_steps=2,
    learning_rate=3e-3, device="cpu", strategy=strategy, zero_stage=stage, eval_steps=4, save_steps=4)
trainer = bf.Trainer(model, args, data, data); logs = []; trainer.log = logs.append; trainer.train()
x = torch.arange(65, 85)[None]
with torch.no_grad():
    mine = model.eval()(x).logits
    if torch.distributed.get_rank() == 0:
        losses = [e["loss"] for e in logs if "loss" in e]
        assert losses[-1] < losses[0], losses
        for folder in ("final",):
            assert torch.allclose(bf.load(f"{out}/{folder}")(x).logits, mine, atol=1e-5)
        assert bf.load(f"{out}/checkpoint-4") is not None
        print("OK")
torch.distributed.destroy_process_group()
"""


@pytest.mark.parametrize("strategy,stage", [("fsdp", 0), ("deepspeed", 2), ("deepspeed", 3)])
def test_sharded_training_two_processes(tmp_path, strategy, stage):
    if strategy == "deepspeed":
        pytest.importorskip("deepspeed")
    if not torch.distributed.is_available() or sys.platform != "linux":
        pytest.skip("needs torch.distributed on Linux")
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    source = os.path.dirname(os.path.dirname(os.path.abspath(bf.__file__)))
    env = {**os.environ, "OMP_NUM_THREADS": "1",
           "PYTHONPATH": source + os.pathsep + os.environ.get("PYTHONPATH", "")}
    result = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", str(script),
         strategy, str(stage), str(tmp_path / "out")], capture_output=True, text=True, timeout=300, env=env)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "OK" in result.stdout


def test_sharded_training_needs_torchrun(monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    model = bf.create("nano", patcher_type="fixed")
    data = bf.ByteDataset(["abc " * 100], 16)
    with pytest.raises(RuntimeError, match="torchrun"):
        bf.Trainer(model, bf.TrainingArguments(strategy="fsdp", device="cpu"), data)
    with pytest.raises(ValueError, match="strategy"):
        bf.Trainer(model, bf.TrainingArguments(strategy="magic", device="cpu"), data)


def test_transformers_round_trip(tmp_path):
    transformers = pytest.importorskip("transformers")
    from bitsformer.integrations import hf

    torch.manual_seed(0)
    model = bf.create("nano")
    hf.export_for_transformers(model, str(tmp_path))
    loaded = transformers.AutoModelForCausalLM.from_pretrained(str(tmp_path)).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(tmp_path))
    x = torch.randint(0, 256, (2, 90))
    with torch.no_grad():
        assert torch.allclose(model(x).logits, loaded(x).logits, atol=1e-5)
    encoded = tokenizer("héllo", return_tensors="pt")
    assert encoded["input_ids"][0].tolist() == list("héllo".encode())
    assert tokenizer.decode(encoded["input_ids"][0]) == "héllo"
    out = loaded.generate(**encoded, max_new_tokens=8, do_sample=False)
    assert tokenizer.decode(out[0], skip_special_tokens=True) == bf.generate(model, "héllo", max_new_bytes=8)
    with pytest.raises(ValueError, match="padding"):
        loaded(x, attention_mask=torch.zeros_like(x))


@pytest.fixture(scope="module")
def server():
    torch.manual_seed(0)
    s = make_server("text-generation", bf.create("nano", patcher_type="fixed"), port=0, api_key="k")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()
    s.server_close()


def _call(url, body=None, key="k"):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=60) as reply:
        return reply.read().decode()


def test_openai_style_endpoints(server):
    assert json.loads(_call(server + "/v1/models"))["data"][0]["id"] == "bitsformer"
    ask = {"prompt": "the sun", "max_tokens": 6, "temperature": 0}
    reply = json.loads(_call(server + "/v1/completions", ask))
    text = reply["choices"][0]["text"]
    assert reply["choices"][0]["finish_reason"] in ("stop", "length")
    assert reply["usage"]["prompt_tokens"] == 7 and reply["usage"]["completion_tokens"] <= 6
    events = [e[6:] for e in _call(server + "/v1/completions", {**ask, "stream": True}).split("\n\n") if e]
    assert events[-1] == "[DONE]"
    assert "".join(json.loads(e)["choices"][0]["text"] for e in events[:-1]) == text
    chat = json.loads(_call(server + "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "seed": 1}))
    assert chat["choices"][0]["message"]["role"] == "assistant"


@pytest.mark.parametrize("path,body,key,code", [
    ("/v1/completions", {"prompt": "a"}, "wrong", 401),
    ("/v1/completions", {"prompt": ""}, "k", 400),
    ("/v1/completions", {"prompt": "a", "n": 2}, "k", 400),
    ("/v1/completions", {"prompt": "a", "stop": [""]}, "k", 400),
    ("/v1/chat/completions", {"messages": ["x"]}, "k", 400),
    ("/v1/chat/completions", [1], "k", 400),
])
def test_openai_errors(server, path, body, key, code):
    with pytest.raises(urllib.error.HTTPError) as error:
        _call(server + path, body, key)
    assert error.value.code == code
