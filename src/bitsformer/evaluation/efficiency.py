"""Measured (not asymptotic) cost. The patcher and local modules are included in every figure."""
from __future__ import annotations

import time

import torch

from ..core.devices import synchronize


@torch.no_grad()
def measure_efficiency(model, lengths=(256, 1024), new_bytes: int = 16, repeats: int = 3, seed: int = 0) -> list:
    model.eval()
    device = model.device
    g = torch.Generator().manual_seed(seed)
    rows = []
    for n in lengths:
        ids = torch.randint(32, 127, (1, n), generator=g).to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        prefill, first, decode = [], [], []
        for _ in range(repeats + 1):                      # first run is warm-up
            state = model.new_cache()
            synchronize(device)
            t0 = time.perf_counter()
            out = model(ids, state=state)
            synchronize(device)
            t1 = time.perf_counter()
            token = out.logits[0, -1].argmax().view(1, 1)
            synchronize(device)
            t2 = time.perf_counter()
            for _ in range(new_bytes):
                token = model(token, state=state).logits[0, -1].argmax().view(1, 1)
            synchronize(device)
            t3 = time.perf_counter()
            prefill.append(t1 - t0)
            first.append(t2 - t0)
            decode.append(t3 - t2)
        med = lambda xs: sorted(xs[1:])[len(xs[1:]) // 2]
        row = {"context_bytes": n, "prefill_bytes_per_s": n / med(prefill),
               "time_to_first_byte_s": med(first), "decode_bytes_per_s": new_bytes / med(decode),
               "kv_cache_bytes": state.kv_nbytes(), "slow_memory_bytes": state.slow_nbytes(),
               "device": str(device)}
        if device.type == "cuda":
            row["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
        else:
            try:
                import resource
                row["process_peak_rss_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            except ImportError:
                pass
        rows.append(row)
    return rows
