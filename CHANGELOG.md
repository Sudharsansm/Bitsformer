# Changelog

## 0.1.0

First release. A pre-1.0 version: the API may still change. Models and tasks, training (DDP, FSDP, DeepSpeed), easy API, Hugging Face
Transformers export, OpenAI-style server, deployment files.

Added compared with the earlier bitsformer.zip (labelled 0.3.0, a different and smaller code base): `5t` and `10t` sizes, the `ngram` variant, the guard against creating huge
models, `sizes`, `plan --gpus`, `calibrate --write`, `--config`, `log.jsonl`, loss averaged over processes,
right padding, a licence, and the names `PreTrainedModel`, `BitsCache`, `BodyOutput`, `CausalLMOutput`,
`PAD_ID`, `BOS_ID`, `EOS_ID`.

Also added: `bf.ByteBitsformer` (every kind of data through the paper's byte architecture) and the
Transformers-style `AutoModelFor...` classes and `AutoTokenizer`.

### Moving from the earlier bitsformer.zip (0.3.0)

It is a different code base. **Models saved by it do not load in 0.1.0.** Changed names:

| earlier zip | 0.1.0 |
|---|---|
| `per_device_train_batch_size` | `batch_size` |
| `gradient_accumulation_steps` | `gradient_accumulation` |
| `max_grad_norm` | `grad_clip` |
| `bf16=True` | `precision="bf16"` |
| `strategy="none"` | `strategy="auto"` |
| resume on by default | `--resume auto` |
| `model.generate(max_new_tokens=)` | `max_new_bytes=` |
| `calibrate_entropy_threshold` | `calibrate_threshold` (takes a model and byte rows) |
| `--bf16`, `--grad-accum`, `--log-steps` | `--precision bf16`, `--accumulation`, `--logging-steps` |
| `train --task recall` | `bitsformer.evaluation.TaskData` in Python |
| `bf.generate` returns new text only | returns prompt plus new text |

Table 1 sizes also differ for some presets (for example `base`), so parameter counts differ.
