"""The paper's Table 4 (A0-A11): one change at a time from a baseline size."""
from __future__ import annotations

import time

import torch

from ..core.devices import synchronize
from ..core.presets import get_config
from ..evaluation.cost import matched_dense_config
from ..models.auto import AutoLM
from ..patch.boundaries import calibrate_threshold


# the synthetic measurements Table 4 asks for, per experiment
EXPERIMENT_TASKS = {
    "A3": ("copy",),                       # BPB, exact copy
    "A4": ("recall",),                     # BPB, recall, latency
    "A6": ("recall", "needle"),            # BPB, retrieval
    "A7": ("needle",),                     # needle accuracy, memory
    "A9": ("copy",),                       # BPB, copy accuracy
}
DEFAULT_TASKS = ("recall", "copy")


def _stage_one(size, train_data, args):
    """Paper 5.2 stage 1: train the patcher once; every adaptive-patch variant then shares it."""
    from dataclasses import replace

    from ..patch.patcher import Patcher
    from ..training.trainer import Trainer

    torch.manual_seed(args.seed)
    patcher = Patcher(get_config(size).patcher_config())
    Trainer(patcher, replace(args, output_dir=f"{args.output_dir}/patcher", context_stages="",
                             rope_scaling_stages="", retrieval_loss_weight=0.0), train_data).train()
    return patcher


def ablation_configs(size: str = "tiny") -> dict:
    """{experiment id: {variant label: (config, extra)}}"""
    base = get_config(size)
    w, G, d_loc = base.attention_window, base.global_every, base.local_hidden_size
    cfg = lambda **kw: get_config(size, **kw)
    one = lambda **kw: (cfg(**kw), {})
    return {
        "A0": {"dense bytes": (get_config(f"dense-{size}"), {}),
               "dense bytes, matched parameters": (matched_dense_config(base), {})},
        "A1": {"fixed patches": one(patcher_type="fixed")},
        "A2": {"adaptive patches": one()},
        "A3": {f"rho={r}": (cfg(), {"target_rho": r}) for r in (3, 4, 6)},
        "A4": {"w/2": one(attention_window=max(1, w // 2)), "w*2": one(attention_window=w * 2),
               "all global": one(global_every=1), "G*2": one(global_every=G * 2)},
        "A5": {"MHA": one(kv_mode="mha"), "GQA": one(), "MLA": one(kv_mode="mla")},
        "A6": {"KV 16-bit": one(), "KV 8-bit": one(kv_cache_bits=8)},
        "A7": {"tiers off": one(), "tier 1+2": one(memory_mode="tiered"),
               "tier 1+2+3": one(memory_mode="tiered", memory_top_k=2)},
        "A8": {"small local": one(local_hidden_size=d_loc // 2), "baseline local": one(),
               "large local": one(local_hidden_size=d_loc * 2)},
        "A9": {"1 latent": one(), "2 latents": one(latents_per_patch=2)},
        "A10": {"n-gram embeddings": one(ngram_buckets=4096)},
        "A11": {"speculative off": one(multi_byte_heads=3), "speculative on": (cfg(multi_byte_heads=3),
                                                                              {"speculative": True})},
    }


def run_ablations(size, train_data, eval_texts, args, experiments=None, seeds=(0, 1, 2), patcher=None,
                  task: str | None = None, task_kwargs=None, context_lengths=(256,),
                  target_rho: float = 4.0) -> list:
    """Train and measure the requested experiments. Returns one row per (experiment, variant, seed).
    All attempted runs are returned, failures included (Appendix B).

    Without ``patcher`` a stage-1 patcher is trained on ``train_data`` first, and tau is calibrated to
    ``target_rho`` (A3 uses its own targets). ``task`` overrides the per-experiment synthetic tasks."""
    from dataclasses import replace

    from ..evaluation import bits_per_byte, make_task, task_accuracy
    from ..inference.generation import speculative_generate
    from ..training.trainer import Trainer

    configs = ablation_configs(size)
    chosen = [v for e, vs in configs.items() if not experiments or e in experiments for v in vs.values()]
    if patcher is None and any(getattr(c, "patcher_type", "fixed") != "fixed" for c, _ in chosen):
        patcher = _stage_one(size, train_data, args)
    sample = [list(t.encode())[:2048] for t in eval_texts]
    rows = []
    for exp, variants in configs.items():
        if experiments and exp not in experiments:
            continue
        for label, (config, extra) in variants.items():
            for seed in seeds:
                row = {"experiment": exp, "variant": label, "seed": seed}
                try:
                    torch.manual_seed(seed)
                    model = AutoLM.from_config(config.from_dict(config.to_dict()))
                    if hasattr(model, "load_patcher") and model.config.patcher_type != "fixed":
                        model.load_patcher(patcher)
                        tau, _ = calibrate_threshold(model, sample, extra.get("target_rho", target_rho))
                        model.config.entropy_threshold, row["tau"] = tau, tau
                    name = f"{exp}-{label}-{seed}".replace(" ", "_").replace("*", "x").replace("/", "_")
                    out_dir = f"{args.output_dir}/{name}"
                    Trainer(model, replace(args, seed=seed, output_dir=out_dir),
                            train_data).train()
                    bpb = bits_per_byte(model, eval_texts, context_lengths)
                    row.update({f"bpb@{k}": v for k, v in bpb.items()})
                    for name in ((task,) if task else EXPERIMENT_TASKS.get(exp, DEFAULT_TASKS)):
                        scores = task_accuracy(model, make_task(name, 64, seed=10_000 + seed,
                                                                **(task_kwargs or {} if task else {})))
                        row.update({f"{name}_{k}": v for k, v in scores.items()})
                    n = max(context_lengths)
                    data = list("".join(eval_texts).encode())[:n]
                    x = torch.tensor([data], device=model.device)
                    with torch.no_grad():
                        state = model.new_cache()
                        began = time.perf_counter()
                        out = model(x, state=state)
                        synchronize(model.device)
                        row["latency_s"] = time.perf_counter() - began
                    row["kv_bytes"], row["slow_bytes"] = state.kv_nbytes(), state.slow_nbytes()
                    body = getattr(model, "model", model)
                    if hasattr(body, "patcher"):                 # patcher cost, part of latency_s
                        with torch.no_grad():
                            began = time.perf_counter()
                            body.boundaries(x)
                            synchronize(model.device)
                            row["patcher_s"] = time.perf_counter() - began
                    if out.num_patches is not None:
                        row["rho"] = x.shape[1] / int(out.num_patches[0])
                    if config.__dict__.get("multi_byte_heads"):
                        began = time.perf_counter()
                        if extra.get("speculative"):
                            _, stats = speculative_generate(model, x[:, :32], max_new_bytes=32)
                            row["acceptance_rate"] = stats.acceptance_rate
                        else:
                            model.generate(x[:, :32], max_new_bytes=32, eos_token_id=None)
                        row["generate_32_s"] = time.perf_counter() - began
                except Exception as error:                      # keep negative results
                    row["error"] = f"{type(error).__name__}: {error}"
                rows.append(row)
    return rows
