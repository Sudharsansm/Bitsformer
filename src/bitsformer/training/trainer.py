"""Training (paper 5): AdamW, warmup + cosine decay, bf16, clipping, context-length stages,
label smoothing, retrieval-consistency loss, distillation, checkpoints and DDP."""
from __future__ import annotations

import inspect
import json
import math
import os
import re
import shutil
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..core.devices import autocast, distributed_backend, pick_device
from ..core.moe import moe_loss
from ..core.outputs import next_byte_loss
from ..core.tokenization import PAD_ID
from ..patch.patcher import Patcher
from .distributed import check_strategy, make_strategy
from .runinfo import run_info, save_run_info


@dataclass
class TrainingArguments:
    output_dir: str = "out"
    max_steps: int = 1000
    batch_size: int = 16
    seq_len: int = 256
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    gradient_accumulation: int = 1
    precision: str = "fp32"            # fp32 | bf16 | fp16
    label_smoothing: float = 0.0
    retrieval_loss_weight: float = 0.0
    multi_byte_weight: float = 0.3
    context_stages: str = ""           # "256:1000,512:500,1024:500" = seq_len:steps (stage 3)
    rope_scaling_stages: str = ""      # "1,1,2" one factor per context stage
    activation_checkpointing: bool = False
    logging_steps: int = 50
    eval_steps: int = 0
    save_steps: int = 0
    seed: int = 0
    device: str = "auto"
    strategy: str = "auto"             # auto | ddp | fsdp | deepspeed (auto: ddp when several processes)
    zero_stage: int = 2                # DeepSpeed ZeRO stage


def parse_stages(args: TrainingArguments) -> list:
    """[(seq_len, last_step_exclusive, rope_scaling or None)]"""
    if not args.context_stages:
        return [(args.seq_len, args.max_steps, None)]
    scales = [float(s) for s in args.rope_scaling_stages.split(",") if s]
    out, total = [], 0
    for i, part in enumerate(args.context_stages.split(",")):
        length, steps = part.split(":")
        total += int(steps)
        out.append((int(length), total, scales[i] if i < len(scales) else None))
    return out


def set_rope_scaling(model, factor: float):
    model.config.rope_scaling = factor
    for module in model.modules():
        if hasattr(module, "scaling"):
            module.scaling = factor


class Trainer:
    """``train_data`` needs ``.batch(batch_size, generator=, seq_len=)``."""

    def __init__(self, model, args: TrainingArguments, train_data, eval_data=None, data_info: dict | None = None,
                 callbacks=None):
        self.model, self.args = model, args
        self.train_data, self.eval_data, self.data_info = train_data, eval_data, data_info
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.device = pick_device(args.device)
        self.callbacks, self.stop = list(callbacks or []), False
        autocast(self.device, args.precision)                   # fail early on a wrong precision
        # fp16 gradients underflow without loss scaling
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=args.precision == "fp16"
                                           and self.device.type != "cpu")
        check_strategy(args, self.device)
        self.sharded = args.strategy in ("fsdp", "deepspeed")
        if self.sharded:
            if any(getattr(c, "restore_best", False) for c in self.callbacks):
                raise ValueError("EarlyStopping(restore_best=True) is not supported with fsdp or deepspeed")
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        self.generator = torch.Generator().manual_seed(args.seed + self.rank)
        if not self.sharded:                       # sharded training moves only its own copy
            self.model.to(self.device)
        if args.activation_checkpointing:
            model.gradient_checkpointing_enable()
        self.optimizer = None if self.sharded else self._make_optimizer(self.model)
        self.step = 0
        self.history = []
        self.log = lambda entry: print(json.dumps(entry), flush=True)    # replace to change the output

    def _make_optimizer(self, model):
        a = self.args
        decay, plain = [], []
        for _, p in model.named_parameters():
            if p.requires_grad:
                (decay if p.dim() >= 2 else plain).append(p)
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": a.weight_decay}, {"params": plain, "weight_decay": 0.0}],
            lr=a.learning_rate, betas=(0.9, 0.95))

    def lr_at(self, step: int, total: int) -> float:
        a = self.args
        if step < a.warmup_steps:
            return a.learning_rate * (step + 1) / a.warmup_steps
        progress = min(1.0, (step - a.warmup_steps) / max(1, total - a.warmup_steps))
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return a.learning_rate * (a.min_lr_ratio + (1 - a.min_lr_ratio) * cosine)

    def _autocast(self):
        return autocast(self.device, self.args.precision)

    def compute_loss(self, module, batch):
        model, a = self.model, self.args
        if isinstance(model, Patcher):
            logits, _ = module(batch["input_ids"])
            return next_byte_loss(logits, batch["labels"]), None
        wanted = {"label_smoothing": a.label_smoothing, "retrieval_loss_weight": a.retrieval_loss_weight,
                  "multi_byte_weight": a.multi_byte_weight}
        accepted = inspect.signature(model.forward).parameters
        out = module(**batch, **{k: v for k, v in wanted.items() if k in accepted})
        return out.loss + moe_loss(model), out

    def train(self) -> dict:
        a = self.args
        stages = parse_stages(a)
        total = stages[-1][1]
        module = self.model
        strategy, original = None, self.model
        if self.sharded:
            strategy = make_strategy(self.model, a, self.device, self._make_optimizer)
            self.model, module, self.optimizer = strategy.model, strategy.module, strategy.optimizer
        elif self.world > 1:
            if not dist.is_initialized():
                dist.init_process_group(distributed_backend(self.device))
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)
            module = torch.nn.parallel.DistributedDataParallel(
                self.model, device_ids=[self.device.index] if self.device.type == "cuda" else None,
                find_unused_parameters=True)
        module.train()
        started, bytes_seen, running, count = time.time(), 0, 0.0, 0
        patches_seen = 0
        pad_seen = size_seen = 0
        self.stop = False
        hooks = self.callbacks if self.rank == 0 else []         # callbacks live on the first process
        for callback in hooks:
            callback.on_start(self)
        while self.step < total and not self.stop:
            length, _, scale = next(s for s in stages if self.step < s[1])
            if scale is not None:
                set_rope_scaling(self.model, scale)
            lr = self.lr_at(self.step, total)
            if strategy:
                strategy.set_lr(lr)
                strategy.zero_grad()
            else:
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                self.optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for micro in range(a.gradient_accumulation):
                batch = self.train_data.batch(a.batch_size, generator=self.generator, seq_len=length)
                batch = {k: v.to(self.device) for k, v in batch.items()}
                sync = (strategy is None and self.world > 1 and micro < a.gradient_accumulation - 1)
                with module.no_sync() if sync else nullcontext():
                    with self._autocast():
                        loss, out = self.compute_loss(module, batch)
                    if getattr(out, "num_patches", None) is not None:
                        patches_seen += int(out.num_patches.sum()) * self.world
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"loss became {loss.item()} at step {self.step}")
                    if strategy:
                        strategy.micro_step(loss, micro)
                    else:
                        self.scaler.scale(loss / a.gradient_accumulation).backward()
                step_loss += float(loss.detach()) / a.gradient_accumulation
                first = next((batch[k] for k in ("input_ids", "decoder_input_ids", "chosen_ids")
                              if k in batch), None)
                bytes_seen += 0 if first is None else first.numel() * self.world
                if first is not None:
                    pad_seen += int((first == PAD_ID).sum())
                    size_seen += first.numel()
            if strategy:
                strategy.step()
            else:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], a.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            self.step += 1
            running, count = running + step_loss, count + 1
            if self.step % a.logging_steps == 0 or self.step == total:
                mean = running / count
                if self.world > 1:                   # average over processes; all of them take part
                    shared = torch.tensor([mean], device=self.device)
                    dist.all_reduce(shared)
                    mean = float(shared) / self.world
                running, count = 0.0, 0
            else:
                mean = None
            if mean is not None and self.rank == 0:
                entry = {"step": self.step, "loss": mean, "lr": lr, "seq_len": length,
                         "bytes_seen": bytes_seen, "patches_seen": patches_seen, "seconds": round(time.time() - started, 1),
                         "padding_fraction": round(pad_seen / size_seen, 4) if size_seen else 0.0}
                self.history.append(entry)
                self.log(entry)
                self._record(entry)
                for callback in hooks:
                    callback.on_log(self, entry)
            if (self.rank == 0 or strategy) and a.eval_steps and self.eval_data is not None \
                    and self.step % a.eval_steps == 0:
                result = self.evaluate()
                if self.rank == 0:
                    self.history.append({"step": self.step, **result})
                    self.log({"step": self.step, **result})
                    self._record({"step": self.step, **result})
                    for callback in hooks:
                        callback.on_evaluate(self, result)
                module.train()
            if a.save_steps and self.step % a.save_steps == 0:
                folder = os.path.join(a.output_dir, f"checkpoint-{self.step}")
                if strategy:                        # gather on all processes, write on one
                    state = strategy.full_state_dict()
                    if self.rank == 0:
                        original.load_state_dict(state)
                        self.model, trained = original, self.model
                        self.save(folder)
                        self.model = trained
                elif self.rank == 0:
                    self.save(folder)
            if self.world > 1:                      # one process decides, all stop together
                flag = torch.tensor([float(self.stop)], device=self.device)
                dist.broadcast(flag, 0)
                self.stop = bool(flag.item())
        for callback in hooks:                      # may bring back the best weights
            callback.on_end(self)
        if strategy:                                # put the full weights back into the caller's model
            original.load_state_dict(strategy.full_state_dict())
            self.model = original.to(self.device)
            self.optimizer = None
        if self.world > 1:                          # give every process the first one's weights
            for tensor in self.model.state_dict().values():
                dist.broadcast(tensor, 0)
        if self.rank == 0:
            self.save(os.path.join(a.output_dir, "final"))
        self.model.eval()
        return {"steps": self.step, "bytes_seen": bytes_seen, "patches_seen": patches_seen,
                "history": self.history}

    def _record(self, entry: dict) -> None:
        """One JSON line per log entry in ``output_dir/log.jsonl``."""
        os.makedirs(self.args.output_dir, exist_ok=True)
        with open(os.path.join(self.args.output_dir, "log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def _is_language_model(self):
        return type(self.model).__name__ in ("BitsformerLM", "DenseLM", "Patcher")

    @torch.no_grad()
    def evaluate(self, max_batches: int = 20) -> dict:
        self.model.eval()
        if not self._is_language_model():
            total, count = 0.0, 0
            for batch in self.eval_data.eval_batches(self.args.batch_size, max_batches):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                total, count = total + float(self.model(**batch).loss), count + 1
            return {} if count == 0 else {"val_loss": total / count}
        nll, n = 0.0, 0
        for batch in self.eval_data.eval_batches(self.args.batch_size, max_batches):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            if isinstance(self.model, Patcher):
                logits = self.model(batch["input_ids"])[0]
            else:
                logits = self.model(batch["input_ids"]).logits
            nll += float(F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                         batch["labels"][:, 1:].reshape(-1), reduction="sum"))
            n += batch["labels"][:, 1:].numel()
        return {} if n == 0 else {"val_loss": nll / n, "val_bits_per_byte": nll / n / math.log(2)}

    def save(self, folder: str) -> None:
        """Write a checkpoint. It appears under its name only once complete, so a stopped run leaves no
        half-written folder with that name."""
        folder = os.path.normpath(folder)
        partial, previous = folder + ".partial", folder + ".previous"
        shutil.rmtree(partial, ignore_errors=True)
        self._write(partial)
        shutil.rmtree(previous, ignore_errors=True)
        if os.path.exists(folder):
            os.replace(folder, previous)
        os.replace(partial, folder)
        shutil.rmtree(previous, ignore_errors=True)

    def _write(self, folder: str) -> None:
        if getattr(self.model, "lora_config", None):      # LoRA: store only the adapter
            from .lora import save_adapter

            save_adapter(self.model, folder)
        else:
            self.model.save_pretrained(folder)
        if not self.sharded:        # optimiser state is spread over processes otherwise: weights only
            torch.save({"optimizer": self.optimizer.state_dict(), "step": self.step,
                        "generator": self.generator.get_state()}, os.path.join(folder, "trainer_state.pt"))
        save_run_info(folder, run_info(self.model, asdict(self.args), self.data_info,
                                       {"history": self.history, "world_size": self.world}))

    def latest_checkpoint(self) -> str | None:
        """The newest ``checkpoint-N`` folder in ``output_dir``, or None."""
        root = self.args.output_dir
        found = [(int(m.group(1)), name) for name in (os.listdir(root) if os.path.isdir(root) else [])
                 if (m := re.fullmatch(r"checkpoint-(\d+)", name))]
        return os.path.join(root, max(found)[1]) if found else None

    def resume(self, folder: str) -> None:
        """Restore weights, optimiser, step and data order from a checkpoint."""
        if self.sharded:
            raise RuntimeError("resuming is not supported with fsdp or deepspeed; load the weights and train again")
        from safetensors.torch import load_model
        if getattr(self.model, "lora_config", None):
            from .lora import load_adapter_weights

            load_adapter_weights(self.model, folder)
        else:
            load_model(self.model, os.path.join(folder, "model.safetensors"))
        self.model.to(self.device)
        state = torch.load(os.path.join(folder, "trainer_state.pt"), map_location="cpu", weights_only=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.generator.set_state(state["generator"])
        self.step = state["step"]


class DistillationTrainer(Trainer):
    """Stage 4: (1-alpha) * next-byte loss + alpha * KL to a frozen teacher with the same vocabulary."""

    def __init__(self, model, teacher, args, train_data, alpha: float = 0.5, temperature: float = 2.0, **kwargs):
        super().__init__(model, args, train_data, **kwargs)
        self.teacher = teacher.to(self.device).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.alpha, self.temperature = alpha, temperature
        self.teacher_seconds = 0.0          # teacher cost is reported separately (5.3)

    def compute_loss(self, module, batch):
        loss, out = super().compute_loss(module, batch)
        began = time.time()
        with torch.no_grad():
            target = self.teacher(batch["input_ids"]).logits
        self.teacher_seconds += time.time() - began
        t = self.temperature
        valid = batch["labels"][:, 1:] != -100
        student = F.log_softmax(out.logits[:, :-1][valid].float() / t, -1)
        teacher = F.log_softmax(target[:, :-1][valid].float() / t, -1)
        kl = F.kl_div(student, teacher, log_target=True, reduction="batchmean") * t * t
        return (1 - self.alpha) * loss + self.alpha * kl, out
