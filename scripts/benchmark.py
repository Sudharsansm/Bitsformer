"""Measure Bitsformer against the dense byte baseline on THIS machine (untrained weights).

    python scripts/benchmark.py --size nano --lengths 256 1024 4096
"""
import argparse
import json

import torch

import bitsformer as bf
from bitsformer.evaluation import measure_efficiency

parser = argparse.ArgumentParser()
parser.add_argument("--size", default="nano")
parser.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 4096])
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = parser.parse_args()

for name in (f"dense-{a.size}", a.size, f"{a.size}-mla", f"{a.size}-tiered"):
    # fixed 4-byte patches so that rho is the paper's assumed 4 without training a patcher
    extra = {} if name.startswith("dense") else {"patcher_type": "fixed", "fixed_patch_len": 4}
    model = bf.create(name, **extra).to(a.device)
    for row in measure_efficiency(model, a.lengths):
        print(json.dumps({"model": name, "parameters": model.num_parameters(), **row}))
