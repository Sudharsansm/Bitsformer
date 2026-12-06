# Bitsformer architecture

> Bitsformer is a modular AI architecture and model-development library designed to provide a unified
> foundation for building, training, and deploying diverse categories of neural network models through
> reusable architectural components and extensible modality-specific implementations.

**What "foundation" means here.** The model families share one core: its attention, feed-forward, memory and
configuration code. They do **not** work automatically for every kind of data. Each kind of input needs an
encoder, each kind of output needs a head, and every model must be trained on data of its own. The library
ships the encoders and heads listed below and lets you register more.

**Relation to the paper.** Only the text models are the full architecture of "A Byte from Everything"; the
others reuse its global model. See [PAPER_COMPLIANCE.md](PAPER_COMPLIANCE.md).

## Three layers

```
Layer 3  Developer tools      training  inference  evaluation  deploy  (+ command line)
Layer 2  Model architectures  models  vision  audio  multimodal
Layer 1  Foundation           core  attention  patch  memory  encoder  decoder
```

Rule, checked by a test: Layer 1 modules do not import Layers 2 or 3 when they are loaded. A few functions
import an upper layer when called (for example the media front ends).

## Modules

| module | responsibility | main names |
|---|---|---|
| `bitsformer.core` | configuration, global backbone, body, sizes, tokenizers, registry | `BitsformerConfig`, `BitsformerModel`, `GlobalStack`, `PreTrainedModel`, `get_config`, `ENCODERS`, `HEADS` |
| `bitsformer.attention` | local window, global, causal and cross-attention; MHA, GQA, MLA | `WindowBlock`, `GlobalAttention`, `CrossAttention` |
| `bitsformer.patch` | adaptive byte patching | `Patcher`, `calibrate_threshold` |
| `bitsformer.memory` | KV cache and three-tier context memory | `BitsformerCache` |
| `bitsformer.encoder` | input-specific encoders | byte, source, bidirectional, media, built-ins for `build_model` |
| `bitsformer.decoder` | output-specific decoders and heads | byte decoder, task heads, built-ins for `build_model` |
| `bitsformer.models` | ready-to-use architectures and auto loading | `BitsformerLM`, seq2seq, text, structured, `ComposedModel`, `AutoLM`, `AutoForTask` |
| `bitsformer.vision` | image and video | classification, segmentation, detection |
| `bitsformer.audio` | audio | classification, text-to-speech |
| `bitsformer.multimodal` | cross-modal models | media-to-text, vision chat, bytes of images and audio |
| `bitsformer.training` | objectives and optimisation | `Trainer`, distillation, DPO, LoRA, datasets, collators |
| `bitsformer.inference` | running models | generation, beam search, chat, speculative decoding, pipelines |
| `bitsformer.evaluation` | measurement | tasks, bits per byte, robustness, efficiency, gates, cost, ablations |
| `bitsformer.deploy` | shipping | int8 weights, precision conversion, export, local server |

`import bitsformer as bf` exposes the common names, so most code never needs the module paths.

## How a composed model works

```
input A -> encoder A -> latents --+
input B -> encoder B -> latents --+--> shared fusion core --> one head --> output
```

Every encoder returns `(latents (batch, length, hidden_size), real (batch, length) bool)`. A learned tag per
modality is added, the latents are concatenated, `fusion_layers` non-causal global layers mix them, and the
head reads the result.

```python
import bitsformer as bf

model = bf.build_model(["image", "text"], "classification", size="nano", num_labels=3,
                       image_size=16, image_patch_size=4)
out = model(image=pixels, text=byte_ids, labels=y)      # any input may be left out
model.save_pretrained("m"); model = bf.load("m")
```

| encoder | input tensor |
|---|---|
| `text` | byte ids `(B, T)`, padded with 256 |
| `series` | numbers `(B, T, series_channels)` |
| `table` | numbers `(B, state_dim)` |
| `image` | `(B, C, H, W)` |
| `video` | `(B, F, C, H, W)` |
| `audio` | waveform `(B, samples)` |

| head | output | labels |
|---|---|---|
| `classification` | `(B, num_labels)` | class ids (see `problem_type`) |
| `embedding` | unit vectors | optional vectors to match |
| `vector` | `(B, horizon, series_channels)` | same shape |
| `text` | byte logits; `generate()` writes text | needs `decoder_input_ids` (`bf.caption_batch`) |

A composed model takes each encoder name once. It has one head. It does not start from a trained language
model's weights; `load_patcher` can copy a trained byte patcher into it.

## Adding a model family

1. Write an encoder, a head, or both.
2. Register it under a name.
3. Use the name in `build_model`. Train with the normal `Trainer`.

```python
import torch, torch.nn as nn, torch.nn.functional as F
import bitsformer as bf
from bitsformer.core import TaskOutput

class GraphInput(nn.Module):                    # nodes (B, N, 8)
    def __init__(self, config):
        super().__init__()
        self.project = nn.Linear(8, config.hidden_size)

    def forward(self, nodes):
        x = self.project(nodes)
        return x, torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)

class ScoreHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.out = nn.Linear(config.hidden_size, 1)

    def forward(self, latents, real, labels=None):
        w = real[..., None].to(latents.dtype)
        score = self.out((latents * w).sum(1) / w.sum(1).clamp_min(1))[:, 0]
        return TaskOutput(loss=None if labels is None else F.mse_loss(score, labels), logits=score)

bf.register_encoder("graph", GraphInput)
bf.register_head("score", ScoreHead)
model = bf.build_model("graph", "score")
```

Loading a saved model that uses your block needs the same registration first. This example encoder ignores
which nodes are connected: a real graph model would put that in the encoder.

For a whole new architecture, subclass `PreTrainedModel`, reuse Layer 1 modules and call
`bf.register_model(MyModel, "my-task")`.
