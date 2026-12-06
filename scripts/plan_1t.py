"""Size and budget of the 1t preset. Nothing is allocated or trained.

    python scripts/plan_1t.py --usd-per-gpu-hour 2.5
"""
import argparse
import json

import bitsformer as bf
from bitsformer.evaluation.cost import plan, training_estimate

p = argparse.ArgumentParser()
p.add_argument("--train-bytes", type=float, default=1e13)
p.add_argument("--rho", type=float, default=4.0)
p.add_argument("--gpus", type=int, default=10_000)
p.add_argument("--usd-per-gpu-hour", type=float)
a = p.parse_args()

config = bf.get_config("1t")
config.save_pretrained("configs/1t")
print(json.dumps({"memory": plan(config, rho=a.rho),
                  "training": training_estimate(config, a.train_bytes, a.rho, a.gpus,
                                                usd_per_gpu_hour=a.usd_per_gpu_hour)}, indent=2))
