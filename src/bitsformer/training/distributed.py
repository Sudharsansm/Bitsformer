"""FSDP and DeepSpeed (ZeRO): split the training state across processes.

Both train a *copy* of the model; when training ends the full weights are put back into your model, so
saving, generating and testing work as usual. Start them with ``torchrun``. Tried only with 2 CPU processes."""
from __future__ import annotations

import copy
import dataclasses
import os

import torch
import torch.distributed as dist

from ..core.backbone import GlobalStack
from ..core.devices import distributed_backend
from ..core.moe import MoEFeedForward

STRATEGIES = ("auto", "ddp", "fsdp", "deepspeed")


def check_strategy(args, device) -> None:
    if args.strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, not {args.strategy!r}")
    if args.strategy not in ("fsdp", "deepspeed"):
        return
    if "RANK" not in os.environ:
        raise RuntimeError(f"strategy={args.strategy!r} must be started with torchrun")
    if args.precision == "fp16":
        raise ValueError(f'{args.strategy} supports precision "fp32" or "bf16" here')
    if args.zero_stage not in (0, 1, 2, 3):
        raise ValueError("zero_stage must be 0, 1, 2 or 3")
    distributed_backend(device)


class _Sharded:
    def __init__(self, model, args, device, make_optimizer):
        if not dist.is_initialized():
            dist.init_process_group(distributed_backend(device))
        if device.type == "cuda":
            torch.cuda.set_device(device)
        self.args, self.device = args, device
        self.model = copy.deepcopy(model).to(device)
        for module in self.model.modules():        # an expert skipped on one process would hang the others
            if isinstance(module, MoEFeedForward):
                module.always_run = True


class FSDP(_Sharded):
    """torch FSDP: every global layer is one shard unit, the rest of the model another."""

    def __init__(self, model, args, device, make_optimizer):
        super().__init__(model, args, device, make_optimizer)
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh(device.type, (dist.get_world_size(),))
        for stack in [m for m in self.model.modules() if isinstance(m, GlobalStack)]:
            for layer in stack.layers:
                fully_shard(layer, mesh=mesh)
        fully_shard(self.model, mesh=mesh)
        self.module = self.model
        self.optimizer = make_optimizer(self.model)         # after sharding, as FSDP requires

    def micro_step(self, loss, micro):
        (loss / self.args.gradient_accumulation).backward()

    def set_lr(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    def step(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        norm = _global_norm(params)
        if self.args.grad_clip and norm > self.args.grad_clip:
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(self.args.grad_clip / (norm + 1e-6))
        self.optimizer.step()

    def full_state_dict(self) -> dict:
        """Collective: every process must call it."""
        from torch.distributed.tensor import DTensor

        return {k: (v.full_tensor() if isinstance(v, DTensor) else v).detach().cpu().clone()
                for k, v in self.model.state_dict().items()}


def _global_norm(params) -> float:
    """Norm over all shards of all gradients."""
    from torch.distributed.tensor import DTensor

    total = torch.zeros((), device=params[0].device if not isinstance(params[0], DTensor)
                        else params[0].to_local().device)
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
        # a replicated (unsharded) gradient is present on every process: count it once
        share = 1.0 if isinstance(p.grad, DTensor) else 1.0 / dist.get_world_size()
        total += g.float().pow(2).sum() * share
    dist.all_reduce(total)
    return float(total.sqrt())


def _let_deepspeed_see_outputs():
    """ZeRO-3 attaches backward hooks to the tensors a module returns, but only looks inside lists,
    tuples and dicts. Bitsformer returns dataclasses, so teach it to look inside those too."""
    from deepspeed.runtime.zero import parameter_offload

    walk = parameter_offload.apply_to_tensors_only
    if getattr(walk, "reads_dataclasses", False):
        return

    def with_dataclasses(function, value, *rest, **kw):
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                setattr(value, field.name, with_dataclasses(function, getattr(value, field.name), *rest, **kw))
            return value
        return walk(function, value, *rest, **kw)

    with_dataclasses.reads_dataclasses = True
    parameter_offload.apply_to_tensors_only = with_dataclasses


class DeepSpeed(_Sharded):
    """DeepSpeed engine with ZeRO stage ``args.zero_stage``."""

    def __init__(self, model, args, device, make_optimizer):
        try:
            import deepspeed
        except ImportError as error:
            raise ImportError('strategy="deepspeed" needs: pip install deepspeed') from error
        super().__init__(model, args, device, make_optimizer)
        self.deepspeed = deepspeed
        if args.zero_stage == 3:
            _let_deepspeed_see_outputs()
        config = {"train_micro_batch_size_per_gpu": args.batch_size,
                  "gradient_accumulation_steps": args.gradient_accumulation,
                  "gradient_clipping": args.grad_clip,
                  "zero_optimization": {"stage": args.zero_stage},
                  "zero_allow_untested_optimizer": True,
                  "steps_per_print": 10 ** 9}
        self.engine = deepspeed.initialize(model=self.model, optimizer=make_optimizer(self.model), config=config,
                                           dist_init_required=False)[0]
        self.module, self.optimizer = self.engine, self.engine.optimizer

    def micro_step(self, loss, micro):
        self.engine.backward(loss)          # DeepSpeed divides by the accumulation steps itself
        self.engine.step()                  # and only updates on the last one

    def set_lr(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def zero_grad(self):
        pass                                # engine.step() clears gradients

    def step(self):
        pass

    def full_state_dict(self) -> dict:
        """Collective: every process must call it."""
        def snapshot():
            return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        if self.args.zero_stage < 3:
            return snapshot()
        from deepspeed.runtime.zero.partition_parameters import GatheredParameters

        with GatheredParameters(list(self.model.parameters())):
            return snapshot()


def make_strategy(model, args, device, make_optimizer):
    return {"fsdp": FSDP, "deepspeed": DeepSpeed}[args.strategy](model, args, device, make_optimizer)
