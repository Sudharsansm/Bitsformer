"""Run Table 4 (A0-A11) on your text and write every attempted run to ablations.json.

    python scripts/run_ablations.py --data texts/ --size tiny --steps 5000 --seeds 0 1 2 --patcher out/patcher/final
"""
import argparse
import json

import bitsformer as bf
from bitsformer.evaluation.ablations import run_ablations
from bitsformer.training.data import deduplicate, split_documents

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--size", default="nano")
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--seq-len", type=int, default=256)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
parser.add_argument("--experiments", nargs="*")
parser.add_argument("--patcher")
parser.add_argument("--output-dir", default="out/ablations")
a = parser.parse_args()

train, val = split_documents(deduplicate(bf.read_documents(a.data)), 0.1)
args = bf.TrainingArguments(output_dir=a.output_dir, max_steps=a.steps, batch_size=a.batch_size,
                            seq_len=a.seq_len, learning_rate=a.lr, warmup_steps=max(1, a.steps // 10))
rows = run_ablations(a.size, bf.ByteDataset(train, a.seq_len), [t for _, t in val], args,
                     experiments=a.experiments, seeds=a.seeds, patcher=a.patcher,
                     context_lengths=(a.seq_len,))
with open(f"{a.output_dir}/ablations.json", "w") as f:
    json.dump(rows, f, indent=2)
print(f"{len(rows)} runs ({sum('error' in r for r in rows)} failed) -> {a.output_dir}/ablations.json")
