<p align="center">
  <img src="https://raw.githubusercontent.com/Sudharsansm/Bitsformer/main/docs/bitsformer.png" width="500" alt="Bitscrape">
</p>

<p align="center">
  <a href="https://pypi.org/project/bitsformer/"><img alt="PyPI" src="https://img.shields.io/pypi/v/bitsformer.svg"></a>
  <a href="https://pypi.org/project/bitsformer/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/bitsformer.svg"></a>
  <a href="https://github.com/Sudharsansm/Bitsformer/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/Sudharsansm/Bitsformer.svg?color=blue"></a>
  <a href="https://github.com/Sudharsansm/Bitsformer/releases"><img alt="GitHub release" src="https://img.shields.io/github/release/Sudharsansm/Bitsformer.svg"></a>
</p>

<h3 align="center">
  <p>Byte-level models - A Byte from Everything</p>
</h3>

**Bitsformer** "A Byte from Everything" is a modular AI architecture and model-development library designed to provide a unified foundation for building, training, and deploying diverse categories of neural network models through reusable architectural components and extensible modality-specific implementations. Bytes are cut into short causal patches. Most attention stays in a local window, and a few layers look at everything. Because every file is bytes, one design can read any kind of data, with no tokenizer and no vocabulary file.

The names follow the style of Hugging Face Transformers (`AutoModelForCausalLM`, `AutoTokenizer`,
`Trainer`, `save_pretrained`), so the code feels familiar.

> **Status: research code, version 0.1.0.** The tests check that the code is consistent, and the toy runs show
> that each model type can learn. They do not show that Bitsformer is better than other models. On real text
> in a short run, the plain dense byte model did better. **No pretrained weights are included.** Only CPU has
> been tested. See [Honest limits](#honest-limits).

<table>
<tr>
<td><b>Easy words</b><br>Five words do everything: <code>learn</code>, <code>ask</code>, <code>test</code>, <code>save</code>, <code>load</code>. Eleven tasks.</td>
<td><b>Any data</b><br>Images, video, audio, series and tables become bytes and go through the paper's own model.</td>
<td><b>Big-model training</b><br>DDP, FSDP and DeepSpeed (ZeRO 0 to 3) with one setting.</td>
<td><b>Deploy</b><br>OpenAI-style server, Docker image, Hugging Face export.</td>
</tr>
</table>

## Try a model

Install Bitsformer with PyTorch. Python 3.9 or newer.

```bash
pip install bitsformer
```
or
```bash
uv add bitsformer
```

Teach a small model and ask it something. This trains in seconds on a CPU.

```python
import bitsformer as bf

ai = bf.Bitsformer("classify")
ai.learn([("great film", "happy"), ("awful film", "unhappy")] * 8)
print(ai.ask("great film"))     # happy
ai.save("my_ai")
```

Start with the [Easy guide](docs/EASY_GUIDE.md). It lists the eleven tasks and the data each one needs.

## Set up your coding agent

Copy this prompt into your coding agent. It makes the agent read the docs in this repo first.

```text
I'm building with Bitsformer (https://github.com/Sudharsansm/Bitsformer). Before you write code:

1. Check the version with `python -c "import bitsformer; print(bitsformer.__version__)"`.
2. Read README.md, then docs/EASY_GUIDE.md and docs/ARCHITECTURE.md in the repo.
3. Run `bitsformer --help` and `bitsformer blocks` to see the commands and building blocks.
4. Do not assume pretrained weights exist. Train a model first, or ask me for one.
```

## Run models

```python
import bitsformer as bf

model = bf.create("tiny")                                  # a language model, untrained
print(bf.generate(model, "Once upon", max_new_bytes=50))   # noise until you train it
model.save_pretrained("my_model")
model = bf.load("my_model")
```

- [Generate](docs/GUIDE.md): `generate`, `stream`, `beam_search`, `chat`, `speculative_generate`, `pipeline`.
- [Transformers-style names](docs/ARCHITECTURE.md): `AutoModelForCausalLM`, `AutoModelForSequenceClassification`,
  `AutoModelForSeq2SeqLM`, `AutoModelForImageClassification` and many more, plus `AutoTokenizer` and `AutoConfig`.
- [Model types](docs/MODEL_TYPES.md): language, encoder-decoder, masked LM, classification, tagging, question
  answering, multiple choice, embeddings, image, video and audio models, detection, segmentation, speech,
  time series, tabular and decision models.

## Everything as bytes

`ByteBitsformer` turns data into bytes, then reads it with the whole paper architecture.

```python
import math
import bitsformer as bf

series = [math.sin(i / 3) + 0.3 * math.sin(i / 7) for i in range(400)]
ai = bf.ByteBitsformer("forecast", "series", device="cpu")
ai.learn(series[:300], steps=500)             # learn from the first 300 numbers
print(ai.test(series[300:])["average_error"])  # error on numbers it has not seen
```

Tasks: `classify`, `describe`, `make`, `forecast`, `segment`. Kinds: `image`, `video`, `audio`, `series`,
`table`. Tested on toy tasks only. Details: [docs/BYTE_NATIVE.md](docs/BYTE_NATIVE.md).

## Train models

```bash
bitsformer train-patcher --preset tiny --data texts/ --output-dir out/patcher --max-steps 5000
bitsformer calibrate --preset tiny --patcher out/patcher/final --data texts/ --target 4
bitsformer train --preset tiny --patcher out/patcher/final --data texts/ \
    --context-stages "256:15000,1024:5000" --lr 3e-4 --output-dir out/tiny
bitsformer generate --model out/tiny/final --prompt "Once upon a time"
```

- **Trainer**: stages 1 to 4 of the paper, bf16, gradient clipping, resume, callbacks, `DistillationTrainer`, `DPOTrainer`.
- **Fine-tune**: `load_backbone`, `apply_lora`, `save_adapter`, `merge_lora`, `finetune-chat`.
- **Many GPUs**: `bf.TrainingArguments(strategy="fsdp")`, or `strategy="deepspeed", zero_stage=0..3`,
  or `torchrun --nproc_per_node N -m bitsformer.cli train ...`.
  Tested with 2 CPU processes only. Resume does not work with FSDP or DeepSpeed.
- **Sweep the learning rate.** On one recall test 1e-3 stayed at chance, while 3e-4 reached 48%.

See [docs/INTEGRATIONS.md](docs/INTEGRATIONS.md) and [docs/HARDWARE.md](docs/HARDWARE.md).

## Serve and deploy

```bash
bitsformer serve --model out/tiny/final            # OpenAI-style /v1 endpoints on this machine
bitsformer export-hf --model out/tiny/final --output-dir hf   # load with Hugging Face Transformers
```

```bash
docker build -t bitsformer:0.1.0 .
docker run -p 127.0.0.1:8000:8000 -e BITSFORMER_API_KEY -v "$PWD/out/tiny/final:/model:ro" bitsformer:0.1.0
```

- **Server**: `/v1/models`, `/v1/completions`, `/v1/chat/completions` (with streaming), `/health`, `/ready`,
  `/metrics`, API key, request limits, graceful stop.
- **Shrink**: `quantize_weights` (int8), `convert_precision` (fp16, bf16).
- **Move**: `to_pytorch`, `from_pytorch`, `export_model` (`torch.export`, tensor-input models only).

Read [docs/DEPLOY.md](docs/DEPLOY.md) first. One server process handles one model call at a time.

## Sizes

Name a size and a variant: `tiny`, `small-mla`, `dense-tiny`. Variants: `mha`, `mla`, `int8`, `tiered`,
`tiered3`, `fixed`, `surprisal`, `global`, `ngram`. Any setting can be changed:
`bf.create("tiny", attention_window=64)`.

| size | Bitsformer parameters | dense byte baseline |
|---|---|---|
| nano (debug) | 0.99 M | 0.76 M |
| tiny | 17.2 M | 12.8 M |
| small | 118 M | 101 M |
| base | 735 M | 695 M |
| large | 4.14 B | 4.03 B |
| xl | 8.70 B | 8.47 B |
| xxl | 25.4 B | 25.0 B |
| xxxl | 55.6 B | 55.0 B |
| 1t / 5t / 10t | 994 B / 4.92 T / 9.93 T | not listed |

Sizes above `small` were only counted. The `1t`, `5t` and `10t` sizes are definitions and budget estimates
(`bitsformer sizes`, `bitsformer plan 10t --gpus 4096`). **This library cannot train them**, because it has no
tensor or pipeline parallelism.

## Honest limits

- **Not shown to be better than a Transformer.** On 20 Python files, held-out bits per byte were 3.14 for
  Bitsformer and 2.84 for the dense byte model (lower is better; the run is too short to rank them).
- **No pretrained weights.** You train your own model.
- **CPU only tested.** Run `bitsformer check --device cuda` on your machine first.
- **FSDP and DeepSpeed** were tried with 2 CPU processes at toy size.
- **vLLM and llama.cpp are not supported.** The Hugging Face export covers language models only, with no
  KV cache and no padding.
- **Server**: text tasks only, one model call at a time, no independent security review.
- **Docker image** is written but was not built in the test environment.
- Cached generation handles one sequence at a time. Patch cutting is a Python loop, slow at large GPU batches.
- Everything outside text goes beyond the paper, which defers images, audio and video.

Full record: [docs/PAPER_COMPLIANCE.md](docs/PAPER_COMPLIANCE.md). Check a model with
`bf.architecture_report(model)`.

## Documentation

| | |
|---|---|
| [Easy guide](docs/EASY_GUIDE.md) | Eleven tasks, five words |
| [Guide](docs/GUIDE.md) | Generate, train, evaluate |
| [Architecture](docs/ARCHITECTURE.md) | Layers, composed models, how to add a model family |
| [Model types](docs/MODEL_TYPES.md) | Every model and its data |
| [Byte native](docs/BYTE_NATIVE.md) | Images, video, audio, series, tables |
| [Integrations](docs/INTEGRATIONS.md) | FSDP, DeepSpeed, Transformers, OpenAI-style server |
| [Hardware](docs/HARDWARE.md) | CPU, GPU, TPU |
| [Deploy](docs/DEPLOY.md) | Docker, nginx, PyPI |
| [Paper compliance](docs/PAPER_COMPLIANCE.md) | What follows the paper and what does not |
| [Glossary](docs/GLOSSARY.md) | Words explained |

## Develop

```bash
git clone https://github.com/Sudharsansm/Bitsformer
cd Bitsformer
pip install -e ".[dev]"
pytest -q            # 319 tests, about 4 minutes on a 2-core CPU
```

Extras: `pip install "bitsformer[hf]"` for Transformers, `"bitsformer[deepspeed]"` for DeepSpeed.
Security issues: see [SECURITY.md](SECURITY.md). Changes: [CHANGELOG.md](CHANGELOG.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
