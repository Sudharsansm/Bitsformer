# Working with other tools

| tool | works? | tested how |
|---|---|---|
| PyTorch DDP | yes | 2 CPU processes |
| PyTorch FSDP | yes | 2 CPU processes |
| DeepSpeed ZeRO stages 0 to 3 | yes | 2 CPU processes, DeepSpeed 0.20.2 |
| Hugging Face Transformers | language model only | Transformers 5.26.0 on CPU |
| OpenAI-style clients | yes, writing and chat | the `openai` Python client, on this machine |
| vLLM | **no** | not built |
| llama.cpp | **no** | not built |

Nothing here has run on a GPU, on more than one machine, or at large scale.

## Large training: FSDP and DeepSpeed

Both split the training state across processes (usually one per GPU).

```python
args = bf.TrainingArguments(strategy="fsdp")                       # or
args = bf.TrainingArguments(strategy="deepspeed", zero_stage=3)    # pip install deepspeed
bf.Trainer(model, args, data).train()
```

```bash
torchrun --nproc_per_node 4 -m bitsformer train --preset small --data texts/ \
    --patcher out/patcher/final --strategy fsdp --output-dir out/small
```

`strategy="auto"` (the default) uses DDP when there are several processes. `ddp` keeps a full copy of the
model on every device; `fsdp` and `deepspeed` stage 3 split the weights too; DeepSpeed stages 1 and 2 split
the optimiser (and gradients). `batch_size` is per process.

Limits:

* FSDP needs PyTorch 2.6 or newer.
* They must be started with `torchrun`. Precision is `fp32` or `bf16`.
* Training works on a copy, then the full weights are written back into your model. Checkpoints hold
  **weights only**, so exact resume is not possible.
* Saving gathers the whole model in memory, so the full weights must fit in each process's memory.
  The model is also built whole before it is split.
* `EarlyStopping(restore_best=True)` is not available; use `restore_best=False`.
* No tensor or pipeline parallelism.
* `DistillationTrainer` and `DPOTrainer` have not been tried with these strategies.
* ZeRO stage 3 needs a small adjustment inside DeepSpeed so it can read Bitsformer's output objects. A new
  DeepSpeed release could break it; the tests would show that.

## Hugging Face Transformers

```bash
bitsformer export-hf --model out/tiny/final --output-dir hf_model
```

```python
from bitsformer.integrations import hf          # needed: registers "bitsformer"
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("hf_model")
tokenizer = AutoTokenizer.from_pretrained("hf_model")
out = model.generate(**tokenizer("Once upon", return_tensors="pt"), max_new_tokens=40)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

`generate`, `pipeline("text-generation", ...)`, the chat template and the Transformers `Trainer` work. Also
`hf.to_transformers(model)` converts in memory. Limits:

* Language model only.
* No KV cache inside Transformers, so writing gets slower as text grows. `bf.generate` uses the cache.
* No padding: batch only texts with the same number of bytes.
* Whoever loads the folder needs Bitsformer installed. Uploading to the Hugging Face Hub has not been tried.

## OpenAI-style server

```bash
BITSFORMER_API_KEY=choose-a-key bitsformer serve --model out/chat/final --task chat
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="choose-a-key")
reply = client.chat.completions.create(model="final", messages=[{"role": "user", "content": "Hi"}])
print(reply.choices[0].message.content)
```

Endpoints: `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, with streaming. Settings
used: `max_tokens` (up to 2048), `temperature`, `top_p`, `stop`, `seed`, `stream`. Token counts are bytes.
Not supported: tools, logprobs, `n` above 1, JSON mode.

One model call runs at a time; there is no TLS and no per-user rate limit. It listens on 127.0.0.1 unless you
say otherwise, and then needs an API key. See [DEPLOY.md](DEPLOY.md).

## Why not vLLM or llama.cpp

Each runs a model through its own engine code. vLLM accepts plugins, and llama.cpp needs the architecture
added in C++ plus a GGUF converter
([vLLM](https://docs.vllm.ai/en/latest/contributing/model/registration/),
[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/development/HOWTO-add-model.md)).
Neither has been written for Bitsformer. A further difficulty is that Bitsformer cuts bytes into patches
whose lengths depend on the text, which differs from the one-token-per-step design those engines expect.
Transformers export does **not** make the model run in vLLM or llama.cpp.
