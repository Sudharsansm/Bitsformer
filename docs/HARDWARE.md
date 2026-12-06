# Hardware

## What has been tested

| hardware | `device=` | status |
|---|---|---|
| CPU | `"cpu"` | **tested** |
| NVIDIA GPU | `"cuda"` | written, **never run** |
| AMD GPU (ROCm) | `"cuda"` | written, **never run** |
| Intel GPU | `"xpu"` | written, **never run** |
| Apple silicon | `"mps"` | written, **never run** |
| Google TPU | `"tpu"` | written, **never run**; see below |
| other chips | | not supported |

"Written" means the code selects the device and moves data to it. A test on CPU checks that the models do not
create tensors on the wrong device. That cannot find missing operations, wrong numbers or slow paths.

**First thing to do on a new machine:**

```bash
bitsformer devices                  # what PyTorch can see
bitsformer check --device cuda      # runs writing, training, memory variants, image, audio, easy words
```

`"ok": true` means those paths ran, and a forward pass matched the CPU. It does not measure speed. If a check
fails, keep the whole output.

Install the PyTorch build for your hardware first: see pytorch.org. Bitsformer does not install it for you.

## Choosing a device

```python
import bitsformer as bf

print(bf.available_devices())
ai = bf.Bitsformer("classify", device="auto")        # best one found; or "cpu", "gpu", "cuda:1", ...
model = bf.create("nano").to(bf.pick_device("auto"))
```

`bitsformer learn ... --device cpu` and `bitsformer ask ... --device cpu` do the same from the terminal.
`bf.load(folder)` loads on the CPU unless you pass `device=`; `bf.Bitsformer.load` picks automatically.

## TPU

Uses Google's **TorchTPU** package (`pip install torch_tpu`, Python 3.11+, on a Cloud TPU machine; follow its
own instructions for the PyTorch version). The older `torch_xla` is deprecated and is **not** supported.
TorchTPU is new. Bitsformer's patch cutting runs in Python and data shapes change from batch to batch, which
is likely to be slow on a TPU. Training on several TPUs is not supported.

## Several GPUs (data parallel)

```bash
torchrun --nproc_per_node 4 train.py                 # a script that calls ai.learn(...) or Trainer
torchrun --nproc_per_node 4 -m bitsformer.cli train --preset tiny --data texts/ ...
```

Tried with **2 CPU processes** only. In your own script, save from one process:
`if os.environ.get("RANK", "0") == "0": ai.save("my_ai")`. Each process keeps a full copy of the model and
draws its own batches.

For FSDP and DeepSpeed (`strategy="fsdp"` or `"deepspeed"`), which split the weights or optimiser across
devices, see [INTEGRATIONS.md](INTEGRATIONS.md); tried with 2 CPU processes only. No tensor or pipeline
parallelism.

## Faster and smaller

* `precision="bf16"` or `"fp16"` in `learn` or `TrainingArguments`. fp16 uses loss scaling on accelerators.
* `activation_checkpointing=True` saves memory while training.
* `bf.quantize_weights(model)` (int8) and `bf.convert_precision(...)`.

Expect modest GPU speed: patches are cut in a Python loop, and no compiled kernels or `torch.compile`
support have been written.

## Training hooks (like Keras callbacks)

```python
data = [("great film", "happy"), ("awful film", "unhappy")] * 8
ai = bf.Bitsformer("classify")
ai.learn(data, steps=100,
         callbacks=[bf.EarlyStopping(monitor="loss", patience=3), bf.CSVLogger("log.csv")])
```

`EarlyStopping` (brings back the best weights), `CSVLogger`, `TensorBoard` (needs `pip install tensorboard`),
or your own: subclass `bf.Callback`. `monitor="val_loss"` needs a `Trainer` with evaluation data.

## Compared with TensorFlow

Bitsformer is a model framework on top of PyTorch. It has no maths engine of its own and no equivalent of
TensorFlow's data pipelines, graph compiler, mobile or browser runtimes (LiteRT, TensorFlow.js), parameter
servers or production serving system.
