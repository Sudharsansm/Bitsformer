"""The paper's staged recipe: train patcher -> freeze and calibrate -> train model -> evaluate.

    python examples/train_on_text.py path/to/texts --steps 300
    python examples/train_on_text.py path/to/texts --preset dense-nano      # byte baseline
"""
import argparse

import torch

import bitsformer as bf
from bitsformer.training.data import deduplicate, manifest, split_documents
from bitsformer.evaluation import bits_per_byte

parser = argparse.ArgumentParser()
parser.add_argument("data")
parser.add_argument("--preset", default="nano")
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--seq-len", type=int, default=256)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--target-rho", type=float, default=4.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output-dir", default="out")
a = parser.parse_args()

torch.manual_seed(a.seed)
train_docs, val_docs = split_documents(deduplicate(bf.read_documents(a.data)), 0.1, a.seed)
train, val = bf.ByteDataset(train_docs, a.seq_len), bf.ByteDataset(val_docs, a.seq_len)
info = manifest(train_docs, val_docs)


def args(name, steps):
    return bf.TrainingArguments(output_dir=f"{a.output_dir}/{name}", max_steps=steps, batch_size=a.batch_size,
                                seq_len=a.seq_len, learning_rate=a.lr, warmup_steps=max(1, steps // 10),
                                logging_steps=max(1, steps // 5), seed=a.seed)


model = bf.create(a.preset)
if hasattr(model, "load_patcher"):
    print("stage 1: patcher")
    patcher = bf.Patcher(model.config.patcher_config())
    bf.Trainer(patcher, args("patcher", a.steps), train).train()
    model.load_patcher(patcher)                                   # copied and frozen
    sample = [b["input_ids"][0].tolist() for b in val.eval_batches(1, 8)]
    tau, rho = bf.calibrate_threshold(model, sample, a.target_rho)
    model.config.entropy_threshold = tau
    print(f"threshold {tau:.3f} gives a mean patch size of {rho:.2f} bytes on held-out text")

print("stage 2: model")
bf.Trainer(model, args("model", a.steps), train, val, info).train()
text = [t for _, t in val_docs]
print("held-out bits per byte:", bits_per_byte(model, text, (a.seq_len,)))
print("sample:", repr(bf.generate(model, "def ", max_new_bytes=80)))
