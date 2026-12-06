# Bitsformer guide

## 1. Models

```python
import bitsformer as bf
model = bf.create("tiny")                       # or bf.BitsformerLM(bf.BitsformerConfig(...))
out = model(input_ids, labels=input_ids)        # out.logits, out.loss, out.num_patches
body = model.model                              # hidden vectors only (width d_loc)
bf.AutoLM.from_pretrained("folder")             # picks the right class
```
`input_ids` are bytes 0-255; 256 PAD, 257 BOS, 258 EOS, 259 SEP. Pad on the right.
`logits[:, t]` predicts byte `t+1`; the loss shifts for you.

## 2. Writing text

```python
bf.generate(model, "Hello", max_new_bytes=100, temperature=0.8, top_p=0.9)
ids = model.generate(input_ids, max_new_bytes=100)

state = model.new_cache()                       # manual loop
out = model(prompt_ids, state=state)
out = model(next_id, state=state)
state.kv_nbytes(), state.slow_nbytes()
saved = state.snapshot()                        # cheap rollback point

ids, stats = bf.speculative_generate(model, input_ids, draft_model=small_model)
# draft_model=model.model.patcher, or None if the model has multi_byte_heads > 0
```
Speculative decoding can be *slower* when the draft is often wrong. Check `stats.acceptance_rate`.

## 3. Training in Python

```python
docs = bf.read_documents("texts/")
data = bf.ByteDataset(docs, seq_len=256)
patcher = bf.Patcher(model.config.patcher_config())
bf.Trainer(patcher, bf.TrainingArguments(output_dir="out/p", max_steps=5000), data).train()
model.load_patcher(patcher)                     # copied and frozen
sample = [b["input_ids"][0].tolist() for b in data.eval_batches(1, 16)]
model.config.entropy_threshold, rho = bf.calibrate_threshold(model, sample, 4.0)
args = bf.TrainingArguments(output_dir="out/m", learning_rate=3e-4, precision="bf16",
                            context_stages="256:15000,1024:5000", rope_scaling_stages="1,1",
                            activation_checkpointing=True, save_steps=1000)
trainer = bf.Trainer(model, args, data)         # trainer.resume("out/m/checkpoint-1000")
trainer.train()
```
For the surprisal rule calibrate the same way (`bf.create("tiny-surprisal")`).
Each saved folder holds `config.json`, `model.safetensors`, `trainer_state.pt` and `run_info.json`.

Tiered memory: use `tiny-tiered` (or `-tiered3`) and set `retrieval_loss_weight`.

To add the memory in stage 3 to a model trained without it (paper 5.2):
`bf.load("out/tiny/final", memory_mode="tiered")`, or `bitsformer train --model out/tiny/final --set
memory_mode=tiered ...`. For a byte baseline with the same parameter count use
`bitsformer.evaluation.cost.matched_dense_config(config)`.
Distillation: `bf.DistillationTrainer(student, teacher, args, data, alpha=0.5)`.

## 4. Source-to-target tasks

```python
model = bf.BitsformerSeq2SeqLM(bf.get_config("tiny", is_encoder_decoder=True))
data = bf.Seq2SeqCollator([("source text", "target text"), ...])
bf.Trainer(model, args, data).train()
out_ids = model.generate(source_ids)
```
Train the patcher on source and target text first, then `model.load_patcher(...)`.

## 5. Evaluation

```python
from bitsformer.evaluation import *
bits_per_byte(model, texts, (256, 1024, 4096))
task_accuracy(model, make_task("needle", 100, length=2048), generate=True)
robustness_report(model)                        # languages, code, bad UTF-8, NFC/NFD
measure_efficiency(model, (1024, 8192))
check_gates(baseline_runs, candidate_runs, {"bpb": ("max_increase", 0.05)})
```
Set gate thresholds after a pilot and freeze them before the main comparison (6.3).
All experiments of Table 4: `python scripts/run_ablations.py --data texts/ --size tiny`. Without `--patcher` it first trains one (stage 1) for `--steps` steps.

## 6. Fine-tuning, chat and LoRA

```python
data = bf.TaskDataset([{"messages": [{"role": "user", "content": "hi"},
                                     {"role": "assistant", "content": "hello"}]}], bf.ChatCollator())
trainable = bf.apply_lora(model, r=8)
bf.Trainer(model, args, data).train()
bf.save_adapter(model, "adapter")               # later: bf.load_adapter(bf.load(folder), "adapter")
bf.chat(model, [{"role": "user", "content": "hi"}])
bf.merge_lora(model)
```

## 7. Deployment and conversion

```python
bf.convert_precision("out/m/final", "out/m-bf16", "bf16")
bf.to_pytorch("out/m/final", "model.pt"); bf.from_pytorch("model.pt", "restored")
bf.export_model(vision_model, "m.pt2", pixel_values=example)   # tensor inputs only, fixed shapes
bf.quantize_weights(model)                                     # int8 weights, in place
```
`bitsformer serve --model out/m/final --task text-generation` listens on 127.0.0.1:8000.
```bash
curl -s localhost:8000/predict -H 'Content-Type: application/json' -d '{"inputs": "Hello"}'
```
Writing and chat models also get OpenAI-style `/v1` endpoints. It has no TLS, and listening beyond this
machine needs an API key. See [DEPLOY.md](DEPLOY.md). See [INTEGRATIONS.md](INTEGRATIONS.md).

## 8. Command line

`tasks, learn, ask` (easy words, see EASY_GUIDE.md), `devices, check` (see HARDWARE.md), and
`presets, info, shapes, patches, train-patcher, calibrate, train, train-task, train-subword, finetune-chat,
chat, quantize, blocks, convert, serve, export-hf, evaluate, generate, bench, cost, plan, ablations`.
Run `bitsformer <command> --help`.

Other model types: [MODEL_TYPES.md](MODEL_TYPES.md). Layers and your own blocks: [ARCHITECTURE.md](ARCHITECTURE.md).
