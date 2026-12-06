"""One place that knows about hardware.

Names: "auto", "cpu", "gpu", "cuda" / "cuda:1" (NVIDIA, and AMD through ROCm, which PyTorch also calls
cuda), "xpu" (Intel), "mps" (Apple), "tpu" (Google, through the separate TorchTPU package).

Only the CPU path has been run by the authors. ``bitsformer check`` tests the others on your machine."""
from __future__ import annotations

import os
from contextlib import nullcontext

import torch


def _tpu_ready() -> bool:
    try:
        import torch_tpu  # noqa: F401  (registers the "tpu" device)

        torch.device("tpu")
        return bool(torch.accelerator.is_available())
    except Exception:
        return False


def _mps_ready() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return backend is not None and backend.is_available()


def _xpu_ready() -> bool:
    xpu = getattr(torch, "xpu", None)
    return xpu is not None and xpu.is_available()


_READY = {"cuda": lambda: torch.cuda.is_available(), "xpu": _xpu_ready, "mps": _mps_ready, "tpu": _tpu_ready}


def available_devices() -> list:
    """The kinds this machine can use, best first. "cpu" is always last."""
    return [kind for kind, ready in _READY.items() if ready()] + ["cpu"]


def pick_device(name="auto") -> torch.device:
    """Turn a name into a torch.device, or explain why it cannot be used."""
    if isinstance(name, torch.device):
        name = str(name)
    name = (name or "auto").lower()
    if name in ("auto", "gpu"):
        found = available_devices()
        kind = found[0]
        if name == "gpu" and kind in ("cpu", "tpu"):
            raise RuntimeError('no GPU found by PyTorch; use device="cpu" or install the GPU build of PyTorch')
        local = os.environ.get("LOCAL_RANK")
        return torch.device(f"{kind}:{local}" if local is not None and kind in ("cuda", "xpu") else kind)
    kind = name.split(":")[0]
    if kind == "cpu":
        return torch.device(name)
    if kind not in _READY:
        raise ValueError(f"unknown device {name!r}; use auto, cpu, gpu, cuda, xpu, mps or tpu")
    if not _READY[kind]():
        hint = {"cuda": "needs an NVIDIA or AMD GPU and the matching PyTorch build",
                "xpu": "needs an Intel GPU and the XPU build of PyTorch",
                "mps": "needs an Apple-silicon Mac",
                "tpu": "needs a Google Cloud TPU machine with `pip install torch_tpu`"}[kind]
        raise RuntimeError(f"device {name!r} is not available here: it {hint}. "
                           f"Available: {', '.join(available_devices())}")
    return torch.device(name)


def autocast(device: torch.device, precision: str):
    """Mixed precision for "bf16" or "fp16"; nothing for "fp32"."""
    if precision == "fp32":
        return nullcontext()
    types = {"bf16": torch.bfloat16, "fp16": torch.float16}
    if precision not in types:
        raise ValueError(f'precision must be "fp32", "bf16" or "fp16", not {precision!r}')
    return torch.autocast(device.type, dtype=types[precision])


def synchronize(device: torch.device) -> None:
    """Wait for queued work, so that timings are real."""
    if device.type == "cpu":
        return
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()


def distributed_backend(device: torch.device) -> str:
    """The process-group backend for data-parallel training on this kind of device."""
    backends = {"cpu": "gloo", "cuda": "nccl", "xpu": "xccl"}
    if device.type not in backends:
        raise RuntimeError(f"multi-process training on {device.type!r} is not supported by Bitsformer")
    return backends[device.type]


def device_report() -> dict:
    """What PyTorch can see."""
    report = {"torch": torch.__version__, "available": available_devices(), "cpu_threads": torch.get_num_threads()}
    if torch.cuda.is_available():
        report["cuda"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        report["cuda_kind"] = "ROCm (AMD)" if getattr(torch.version, "hip", None) else "CUDA (NVIDIA)"
    return report
