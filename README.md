# Bitsformer

Bitsformer is a modular AI architecture and model-development library designed to provide a unified
foundation for building, training, and deploying diverse categories of neural network models through
reusable architectural components and extensible modality-specific implementations.

The core is the byte-level architecture of the proposal **"A Byte from Everything"** (Sudharsan SM, Bitsophia
Research): raw bytes, short causal patches, attention mostly in a local window and sometimes over everything.
The names follow the style of Hugging Face `transformers`.

> **Status: research code, version 0.1.0.** The tests check that the implementation is consistent, and the
> toy runs show that each model type can learn. Neither shows that Bitsformer is better than other models.
> On real text in a short run, the plain dense byte model did better. No pretrained weights are included.
> Nothing has been run on a GPU or TPU.

## Easy words

```python
import bitsformer as bf

ai = bf.Bitsformer("classify")
ai.learn([("great film", "happy"), ("awful film", "unhappy")] * 8)
print(ai.ask("great film"))
ai.save("my_ai")
```

Eleven tasks, five words (`learn`, `ask`, `test`, `save`, `load`). Start with
[`docs/EASY_GUIDE.md`](docs/EASY_GUIDE.md).

## Everything as bytes

`bf.ByteBitsformer` turns images, video, audio, series and tables into bytes and reads them with the paper's own
architecture (classify, describe, make, forecast, segment). Tested on toy tasks only. See
[`docs/BYTE_NATIVE.md`](docs/BYTE_NATIVE.md). The Transformers-style names exist too: `AutoModelForCausalLM`,
`AutoModelForSequenceClassification`, `AutoModelForSeq2SeqLM`, `AutoModelForImageClassification`, ...,
`AutoTokenizer`, `AutoConfig`.

## Hardware

`device="auto"` picks CPU, NVIDIA or AMD GPU, Intel GPU, Apple silicon or TPU. **Only CPU has been tested.**
Run `bitsformer check --device cuda` on your machine first. See [`docs/HARDWARE.md`](docs/HARDWARE.md).

## Works with other tools

```python
bf.TrainingArguments(strategy="fsdp")                      # or "deepspeed", with zero_stage=0..3
```

```bash
bitsformer export-hf --model out/final --output-dir hf     # then load with Hugging Face Transformers
bitsformer serve --model out/final                         # OpenAI-style /v1 endpoints, on this machine
```

FSDP and DeepSpeed were tested with 2 CPU processes only. **vLLM and llama.cpp are not supported.**
Details and limits: [`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md).

## Deploy

```bash
docker build -t bitsformer:0.1.0 .
docker run -p 127.0.0.1:8000:8000 -e BITSFORMER_API_KEY -v "$PWD/out/m/final:/model:ro" bitsformer:0.1.0
```

Read [`docs/DEPLOY.md`](docs/DEPLOY.md) first: you need your own trained model, and one server process handles
one model call at a time. Apache-2.0 licence. Changes: [`CHANGELOG.md`](CHANGELOG.md).

## Install

```bash
pip install -e ".[dev]"      # Python 3.9+, torch 2.1+, safetensors; dev adds pytest
pytest                       # about a minute and a half on a 2-core CPU
```

## Quick start

```python
import bitsformer as bf

model = bf.create("tiny")                                   # a language model, untrained
print(bf.generate(model, "Once upon", max_new_bytes=50))    # noise until trained
model.save_pretrained("my_model"); model = bf.load("my_model")

mm = bf.build_model(["image", "text"], "classification", num_labels=3)   # compose your own
```

## Three layers

| layer | modules |
|---|---|
| Foundation | `core` `attention` `patch` `memory` `encoder` `decoder` |
| Model architectures | `models` `vision` `audio` `multimodal` |
| Developer tools | `training` `inference` `evaluation` `deploy`, command line |

Details, the composed-model design and how to add a model family: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

**One core, not automatic support for everything.** The tensor-based media models share only the global model;
the byte path (`ByteBitsformer`) uses the whole paper architecture but suits small signals. Each model still
needs its own training data.

## Model types

Language modelling, encoder-decoder, masked LM, classification, tagging, question answering, multiple choice,
embeddings, preference and chat tuning; image, video and audio classification; segmentation and detection;
image, video and speech to text; multi-image chat; text-to-speech; time series; tabular; decision models; and
your own combinations. See [`docs/MODEL_TYPES.md`](docs/MODEL_TYPES.md). Everything outside text goes beyond
the paper, which defers images, audio and video.

## Developer tools

| need | use |
|---|---|
| train | `Trainer`, `DistillationTrainer`, `DPOTrainer`; stages, bf16, clipping, resume (not with FSDP/DeepSpeed), DDP, FSDP, DeepSpeed |
| fine-tune | `load_backbone`, `apply_lora` / `save_adapter` / `merge_lora`, `finetune-chat` |
| run | `generate`, `stream`, `beam_search`, `chat`, `speculative_generate`, `pipeline` |
| evaluate | `bitsformer.evaluation` |
| shrink | `quantize_weights` (int8), `convert_precision` (fp16, bf16) |
| move | `to_pytorch`, `from_pytorch`, `export_model` (`torch.export`) |
| serve | `bitsformer serve --model folder` (OpenAI-style `/v1`) |
| Transformers | `bitsformer export-hf` |

Limits of the deployment tools:

* **Export** works for tensor-input models only, with fixed input shapes. Models that read or write bytes
  cannot be exported, because patch cutting depends on the data.
* **The server** is for local use: text tasks only, no TLS, one model call at a time. See `docs/DEPLOY.md`.
* **Conversion** is between Bitsformer folders and a plain PyTorch file. It does not convert other libraries'
  checkpoints. A smaller file loads back into 32-bit parameters.

## Train a language model (the paper's stages)

```bash
bitsformer train-patcher --preset tiny --data texts/ --output-dir out/patcher --max-steps 5000
bitsformer calibrate --preset tiny --patcher out/patcher/final --data texts/ --target 4
bitsformer train --preset tiny --set entropy_threshold=3.2 --patcher out/patcher/final \
    --data texts/ --context-stages "256:15000,1024:5000" --lr 3e-4 --output-dir out/tiny   # use YOUR threshold
bitsformer generate --model out/tiny/final --prompt "Once upon a time"
```

Or `python examples/train_on_text.py texts/`. Several GPUs: `torchrun --nproc_per_node N -m bitsformer.cli
train ...` (DDP; tested with 2 CPU processes only).

**Sweep the learning rate.** On one recall test 1e-3 stayed at chance, while 3e-4 reached 48% exact match.

Other commands: `bitsformer --help`.

## Sizes

`size[-variant]`, for example `tiny`, `small-mla`, `dense-tiny`. Variants: `mha`, `mla`, `int8`, `tiered`,
`tiered3`, `fixed`, `surprisal`, `global`, `ngram`. Any setting can be changed: `bf.create("tiny", attention_window=64)`.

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
| 1t | 994.4 B | not listed |
| 5t | 4.92 T | not listed |
| 10t | 9.93 T | not listed |

Sizes above `small` were only counted. `1t`, `5t` and `10t` are definitions and budget estimates
(`bitsformer sizes`, `bitsformer plan 10t --gpus 4096`): **this library cannot train them**, since it has no tensor or pipeline parallelism, and its FSDP and DeepSpeed
training has only been tried at toy size.

## Toy results (one seed, 2-core CPU, tiny made-up tasks)

These show that the parts can learn. They say nothing about quality on real data.

`python examples/all_model_types.py`: 13 text, media and caption types, each 1.00 on unseen examples.

`python examples/advanced_features.py`:

| check | score |
|---|---|
| composed image + text model (needs both inputs; chance 0.50) | 1.00 |
| mixture of experts, classification | 1.00 |
| chat, then new behaviour through LoRA | 1.00 / 1.00 |
| two-image chat | 1.00 |
| segmentation (foreground IoU) | 1.00 |
| detection (one box per image) | 1.00 |
| text-to-speech (waveform variance explained) | 1.00 |
| forecasting (mean error; repeating the last value: 2.53) | 0.02 |
| tabular | 0.97 |
| decision model | 0.99 |
| byte-by-byte image generation (memorising 2 patterns only) | 1.00 |

Reversing a 4-digit number (`examples/translate_toy.py`): 100 of 100 unseen.

**Where Bitsformer did not win:** on 20 Python standard-library files, 300 steps per stage, held-out bits per
byte were **3.14 for Bitsformer and 2.84 for the dense byte model** (lower is better; the run is far too
short to rank them). On a two-pair recall task at lr 1e-3, dense reached 57% and Bitsformer with 4-byte
patches 34%.

## How closely this follows the paper

Text models follow the paper. Other model types reuse only its global model. The section-by-section record,
the choices made where the paper is silent, and what is not built are in
[`docs/PAPER_COMPLIANCE.md`](docs/PAPER_COMPLIANCE.md). Check a model with `bf.architecture_report(model)`.

## Limits

* Cached generation handles one sequence at a time. Training and full forward passes are batched.
* Patch cutting is a Python loop, which will be slow on GPUs at large batch sizes.
* Tiered memory does not combine with MLA, the 8-bit cache or the encoder-decoder; its training path uses
  O(T²) memory.
* Media models take tensors; there is no file loading.
* Licence: Apache-2.0 (`LICENSE`).
