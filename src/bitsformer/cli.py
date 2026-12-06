"""Command line: ``bitsformer <command> --help``."""
from __future__ import annotations

import argparse
import ast
import json
import math
import random
import sys

import torch
import torch.nn.functional as F

from . import __version__
from .models.auto import AutoConfig, AutoForTask, AutoLM
from .inference.chat_format import ChatCollator, chat
from .evaluation.cost import kv_cache_bytes, plan, size_table, training_estimate, worked_illustration
from .training.data import ByteDataset, deduplicate, manifest, read_documents, split_documents
from .training.lora import apply_lora, load_adapter
from .deploy.quantization import model_nbytes, quantize_weights
from .inference.easy import create, generate, load, patches
from .patch.patcher import Patcher
from .patch.boundaries import calibrate_threshold
from .training.collators import ClassificationCollator, EmbeddingCollator, MaskedLMCollator, MultipleChoiceCollator, QuestionAnsweringCollator, TaskDataset, TokenClassificationCollator, read_jsonl
from .core.presets import SIZES, get_config, list_presets
from .training.runinfo import shape_table
from .core.tokenization import SubwordTokenizer
from .training.trainer import Trainer, TrainingArguments


def _overrides(pairs):
    out = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value
    return out


def _model(args):
    if getattr(args, "model", None):
        return load(args.model, **_overrides(getattr(args, "set", None)))
    if getattr(args, "config", None):
        return AutoLM.from_config(AutoConfig.from_pretrained(args.config, **_overrides(args.set)))
    return create(args.preset, **_overrides(args.set))


def _data(args):
    docs = deduplicate(read_documents(args.data))
    train, val = split_documents(docs, args.val_fraction, args.seed)
    if not val:
        print("note: one document only, so there is no validation split", file=sys.stderr)
    return ByteDataset(train, args.seq_len), (ByteDataset(val, args.seq_len) if val else None), manifest(train, val)


def _training_args(args):
    return TrainingArguments(
        output_dir=args.output_dir, max_steps=args.max_steps, batch_size=args.batch_size, seq_len=args.seq_len,
        learning_rate=args.lr, warmup_steps=min(args.warmup, args.max_steps // 10 + 1), precision=args.precision,
        context_stages=args.context_stages, rope_scaling_stages=args.rope_scaling_stages,
        gradient_accumulation=args.accumulation, activation_checkpointing=args.activation_checkpointing,
        label_smoothing=args.label_smoothing, retrieval_loss_weight=args.retrieval_weight,
        eval_steps=args.eval_steps, save_steps=args.save_steps, seed=args.seed, device=args.device,
        logging_steps=args.logging_steps, strategy=args.strategy, zero_stage=args.zero_stage)


TEXT_TASKS = ("sequence-classification", "token-classification", "question-answering",
              "multiple-choice", "masked-lm", "sentence-embedding")


def _train_task(args):
    records = read_jsonl(args.data)
    settings = _overrides(args.set)
    names = args.labels.split(",") if args.labels else None
    kind = settings.get("problem_type", "single_label")
    if args.task == "sequence-classification" and names is None and kind != "regression":
        names = sorted({str(x) for r in records for x in
                        (r["label"] if kind == "multi_label" else [r["label"]])})
        for r in records:
            r["label"] = [str(x) for x in r["label"]] if kind == "multi_label" else str(r["label"])
    if args.task == "token-classification" and names is None:
        names = ["O"] + sorted({s[2] for r in records for s in r.get("spans", [])})
    if names:
        settings["label_names"] = names
    if kind == "regression":
        settings.setdefault("num_labels", 1)
    collators = {
        "sequence-classification": lambda: ClassificationCollator(names, kind, args.seq_len),
        "token-classification": lambda: TokenClassificationCollator(names, args.seq_len),
        "question-answering": lambda: QuestionAnsweringCollator(args.seq_len),
        "multiple-choice": lambda: MultipleChoiceCollator(args.seq_len),
        "masked-lm": lambda: MaskedLMCollator(max_length=args.seq_len, seed=args.seed),
        "sentence-embedding": lambda: EmbeddingCollator(args.seq_len),
    }
    torch.manual_seed(args.seed)
    if args.backbone:                      # shape settings come from the trained language model
        base = load(args.backbone).config.to_dict()
        config = type(load(args.backbone).config).from_dict(base, **settings)
    else:
        config = get_config(args.preset, **settings)
    model = AutoForTask.from_config(args.task, config)
    if args.backbone:
        model.load_backbone(args.backbone)
    elif args.patcher:
        model.load_patcher(args.patcher)
    elif config.patcher_type != "fixed":
        print("warning: the patcher is untrained; pass --backbone or --patcher", file=sys.stderr)
    random.Random(args.seed).shuffle(records)
    held = int(len(records) * args.val_fraction)
    data = TaskDataset(records[held:], collators[args.task]())
    val = TaskDataset(records[:held], collators[args.task]()) if held else None
    Trainer(model, _training_args(args), data, val).train()


def _train_subword(args):
    """Subword dense baseline (Table 3): train the tokenizer, then a dense model on its ids."""
    docs = deduplicate(read_documents(args.data))
    train, val = split_documents(docs, args.val_fraction, args.seed)
    tokenizer = SubwordTokenizer.train([t for _, t in train], args.vocab_size)
    torch.manual_seed(args.seed)
    model = AutoLM.from_config(get_config(args.preset if args.preset.startswith("dense") else f"dense-{args.preset}",
                                          vocab_size=max(tokenizer.vocab_size, 260), **_overrides(args.set)))
    tokenizer.save_pretrained(args.output_dir)
    data = ByteDataset(train, args.seq_len, tokenizer)
    info = manifest(train, val, unit="subword tokens", vocab_size=tokenizer.vocab_size)
    Trainer(model, _training_args(args), data, None, info).train()
    tokenizer.save_pretrained(f"{args.output_dir}/final")
    if val:
        held = ByteDataset(val, args.seq_len, tokenizer)
        nll, n = 0.0, 0
        model.eval().cpu()
        with torch.no_grad():
            for batch in held.eval_batches(args.batch_size):
                logits = model(batch["input_ids"]).logits[:, :-1]
                target = batch["labels"][:, 1:]
                nll += float(F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="sum"))
                n += sum(len(tokenizer.decode([i]).encode()) for i in target.flatten().tolist())
        if n:
            print(json.dumps({"val_bits_per_byte": nll / n / math.log(2)}))


def main(argv=None):
    p = argparse.ArgumentParser(prog="bitsformer", description="Bitsformer byte-level models")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, help, source=False, data=False, training=False):
        s = sub.add_parser(name, help=help)
        if source:
            s.add_argument("--model", help="saved model folder")
            s.add_argument("--preset", default="nano")
            s.add_argument("--config", help="a config.json to build a new model from (instead of --preset)")
            s.add_argument("--set", nargs="*", metavar="KEY=VALUE")
        if data:
            s.add_argument("--data", required=True, help="text file or folder")
            s.add_argument("--val-fraction", type=float, default=0.05)
            s.add_argument("--seq-len", type=int, default=256)
            s.add_argument("--seed", type=int, default=0)
        if training:
            s.add_argument("--output-dir", default="out")
            s.add_argument("--max-steps", type=int, default=1000)
            s.add_argument("--batch-size", type=int, default=16)
            s.add_argument("--lr", type=float, default=3e-4)
            s.add_argument("--warmup", type=int, default=100)
            s.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
            s.add_argument("--accumulation", type=int, default=1)
            s.add_argument("--context-stages", default="", help='e.g. "256:1000,1024:500"')
            s.add_argument("--rope-scaling-stages", default="")
            s.add_argument("--activation-checkpointing", action="store_true")
            s.add_argument("--label-smoothing", type=float, default=0.0)
            s.add_argument("--retrieval-weight", type=float, default=0.0)
            s.add_argument("--eval-steps", type=int, default=0)
            s.add_argument("--save-steps", type=int, default=0)
            s.add_argument("--logging-steps", type=int, default=50)
            s.add_argument("--device", default="auto")
            s.add_argument("--strategy", choices=["auto", "ddp", "fsdp", "deepspeed"], default="auto",
                           help="several processes: start with torchrun")
            s.add_argument("--zero-stage", type=int, choices=[0, 1, 2, 3], default=2, help="DeepSpeed ZeRO stage")
        return s

    add("presets", "list preset names")
    add("info", "settings and parameter count", source=True)
    add("shapes", "name, shape and size of every parameter", source=True)
    s = add("patches", "show how text is cut", source=True)
    s.add_argument("--text", required=True)
    add("train-patcher", "stage 1: train the entropy model", source=True, data=True, training=True)
    s = add("calibrate", "choose the threshold for a target patch size", source=True, data=True)
    s.add_argument("--patcher", help="trained patcher folder")
    s.add_argument("--target", type=float, default=4.0)
    s.add_argument("--write", action="store_true", help="save the threshold into the --model folder")
    s = add("train", "stage 2/3: train a model", source=True, data=True, training=True)
    s.add_argument("--patcher", help="trained patcher folder (will be frozen)")
    s.add_argument("--resume", help='checkpoint folder, or "auto" for the newest in --output-dir')
    s = add("train-task", "classification, tagging, QA, choice, masked LM, embeddings (JSONL data)",
            source=True, data=True, training=True)
    s.add_argument("--task", required=True, choices=TEXT_TASKS)
    s.add_argument("--labels", help="comma separated label names")
    s.add_argument("--backbone", help="trained BitsformerLM folder to fine-tune from")
    s.add_argument("--patcher", help="trained patcher folder")
    s = add("train-subword", "subword dense baseline", source=True, data=True, training=True)
    s.add_argument("--vocab-size", type=int, default=1024)
    s = add("finetune-chat", 'instruction tuning, JSONL {"messages": [...]}', data=True, training=True)
    s.add_argument("--model", required=True, help="trained model folder")
    s.add_argument("--lora", type=int, default=0, help="LoRA rank; 0 trains all weights")
    s = add("chat", "talk to a model")
    s.add_argument("--model", required=True)
    s.add_argument("--adapter")
    s.add_argument("--message", help="one message; without it, an interactive loop")
    s.add_argument("--max-new-bytes", type=int, default=256)
    s.add_argument("--temperature", type=float, default=0.0)
    s = add("quantize", "save an 8-bit-weight copy")
    s.add_argument("--model", required=True)
    s.add_argument("--output-dir", required=True)
    add("blocks", "list the encoders, heads and model types you can build with")
    s = add("convert", "save a model folder in another precision")
    s.add_argument("--model", required=True)
    s.add_argument("--output-dir", required=True)
    s.add_argument("--dtype", default="bf16", choices=["fp32", "fp16", "bf16"])
    s = add("serve", "local JSON server for a text task")
    s.add_argument("--model", required=True)
    s.add_argument("--task", default="text-generation")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--api-key", help="require this key (better: set BITSFORMER_API_KEY)")
    s.add_argument("--device", default="cpu")
    s.add_argument("--max-input-bytes", type=int, default=8192)
    s.add_argument("--max-queue", type=int, default=8)
    s.add_argument("--max-seconds", type=float, default=120.0)
    s.add_argument("--allow-unauthenticated", action="store_true",
                   help="listen beyond this machine without a key (only behind something that checks callers)")
    s = add("export-hf", "write a folder that Hugging Face Transformers can load")
    s.add_argument("--model", required=True)
    s.add_argument("--output-dir", required=True)
    add("evaluate", "bits per byte, tasks and robustness", source=True, data=True)
    s = add("generate", "write text", source=True)
    s.add_argument("--prompt", required=True)
    s.add_argument("--max-new-bytes", type=int, default=100)
    s.add_argument("--temperature", type=float, default=0.0)
    s.add_argument("--top-p", type=float, default=1.0)
    s = add("bench", "measure speed and memory on this machine", source=True)
    s.add_argument("--lengths", type=int, nargs="+", default=[256, 1024])
    s = add("cost", "attention-pair and cache arithmetic", source=True)
    s.add_argument("--context-bytes", type=int, default=32768)
    s.add_argument("--rho", type=float, default=4.0)
    s = add("plan", "memory plan for each size", source=False)
    s.add_argument("sizes", nargs="*", default=list(SIZES))
    s.add_argument("--gpus", type=int, help="also estimate training time on this many GPUs")
    s.add_argument("--gpu-memory", type=float, default=80, help="GB per GPU")
    s.add_argument("--train-bytes", type=float, default=1e13)
    add("sizes", "exact parameter count of every size")
    s = add("ablations", "list Table 4 experiments")
    s.add_argument("--size", default="tiny")

    s = add("tasks", "easy words: list the tasks and their data")
    s = add("learn", "easy words: learn a task from a file and save it")
    s.add_argument("task", choices=["write", "chat", "translate", "classify", "answer", "similar"])
    s.add_argument("file", help="text file or folder for write; otherwise a .csv with a header line")
    s.add_argument("--save", required=True, help="folder to save into")
    s.add_argument("--steps", type=int)
    s.add_argument("--device", default="auto")
    s = add("ask", "easy words: ask a saved model")
    s.add_argument("folder")
    s.add_argument("text", nargs="+", help="the question; for answer and similar give two texts")
    s.add_argument("--length", type=int, default=100)
    s.add_argument("--device", default="auto")
    add("devices", "show the hardware PyTorch can use")
    s = add("check", "test that Bitsformer works on a device")
    s.add_argument("--device", default="auto")

    args = p.parse_args(argv)
    show = lambda obj: print(json.dumps(obj, indent=2, default=str, ensure_ascii=False))
    c = args.command

    if c in ("tasks", "learn", "ask"):
        from .simple import Bitsformer, tasks

        if c == "tasks":
            tasks()
        elif c == "learn":
            Bitsformer(args.task, device=args.device).learn(args.file, steps=args.steps).save(args.save)
            print(f"saved to {args.save}")
        else:
            if len(args.text) > 2:
                p.error("give one or two texts; put quotes around a sentence")
            print(Bitsformer.load(args.folder, args.device).ask(*args.text, length=args.length))
        return
    if c == "devices":
        from .core.devices import device_report

        show(device_report())
        return
    if c == "check":
        from .evaluation.hardware import check_device

        result = check_device(args.device)
        show(result)
        if not result["ok"]:
            raise SystemExit(1)
        return
    if c == "presets":
        print("\n".join(list_presets()))
    elif c == "info":
        m = _model(args)
        show({"parameters": m.num_parameters(), "config": m.config.to_dict()})
    elif c == "shapes":
        for name, shape, n in shape_table(_model(args)):
            print(f"{name:70s} {str(shape):18s} {n}")
    elif c == "patches":
        show([x.decode("utf-8", "replace") for x in patches(_model(args), args.text)])
    elif c == "train-patcher":
        train, val, info = _data(args)
        config = get_config(args.preset, **_overrides(args.set))
        torch.manual_seed(args.seed)
        Trainer(Patcher(config.patcher_config()), _training_args(args), train, val, info).train()
    elif c == "calibrate":
        train, val, _ = _data(args)
        m = _model(args)
        if args.patcher:
            m.load_patcher(args.patcher)
        source = val or train
        rows = [b["input_ids"][0].tolist() for b in source.eval_batches(1, 16, min(1024, len(source.ids)))]
        tau, rho = calibrate_threshold(m, rows, args.target)
        if args.write:
            if not args.model:
                raise SystemExit("--write needs --model")
            m.config.replace(entropy_threshold=tau).save_pretrained(args.model, type(m).__name__)
        show({"entropy_threshold": tau, "mean_patch_size": rho, "written": bool(args.write),
              "use": f"--set entropy_threshold={tau:.4f}"})
    elif c == "train":
        train, val, info = _data(args)
        torch.manual_seed(args.seed)
        m = _model(args)
        if args.patcher:
            m.load_patcher(args.patcher)
        elif hasattr(m, "load_patcher") and not args.model and not args.resume \
                and m.config.patcher_type != "fixed":
            print("warning: the patcher is untrained and frozen; run train-patcher first", file=sys.stderr)
        trainer = Trainer(m, _training_args(args), train, val, info)
        if args.resume:
            folder = trainer.latest_checkpoint() if args.resume == "auto" else args.resume
            if folder:
                trainer.resume(folder)
        trainer.train()
    elif c == "train-task":
        _train_task(args)
    elif c == "train-subword":
        _train_subword(args)
    elif c == "finetune-chat":
        records = read_jsonl(args.data)
        torch.manual_seed(args.seed)
        m = load(args.model)
        if args.lora:
            apply_lora(m, r=args.lora, alpha=args.lora * 2)
        random.Random(args.seed).shuffle(records)
        held = int(len(records) * args.val_fraction)
        collate = ChatCollator(args.seq_len)
        trainer = Trainer(m, _training_args(args), TaskDataset(records[held:], collate))
        trainer.train()
    elif c == "chat":
        m = load(args.model)
        if args.adapter:
            load_adapter(m, args.adapter)
        history = []
        while True:
            try:
                text = args.message or input("you> ")
            except EOFError:
                break
            if not text.strip():
                break
            history.append({"role": "user", "content": text})
            reply = chat(m, history, max_new_bytes=args.max_new_bytes, temperature=args.temperature)
            print(reply)
            history.append({"role": "assistant", "content": reply})
            if args.message:
                break
    elif c == "quantize":
        m = load(args.model)
        before = model_nbytes(m)
        quantize_weights(m).save_pretrained(args.output_dir)
        show({"bytes_before": before, "bytes_after": model_nbytes(m)})
    elif c == "blocks":
        from .core.registry import ENCODERS, HEADS
        from .models.auto import TASKS

        show({"encoders": ENCODERS.names(), "heads": HEADS.names(), "model_types": sorted(TASKS)})
    elif c == "convert":
        from .deploy.conversion import convert_precision

        show(convert_precision(args.model, args.output_dir, args.dtype))
    elif c == "serve":
        from .deploy.server import serve

        serve(args.task, args.model, args.host, args.port, args.api_key, device=args.device,
              max_input_bytes=args.max_input_bytes, max_queue=args.max_queue, max_seconds=args.max_seconds,
              allow_unauthenticated=args.allow_unauthenticated)
    elif c == "export-hf":
        from .integrations.hf import export_for_transformers

        export_for_transformers(args.model, args.output_dir)
        show({"saved": args.output_dir, "load": "import bitsformer.integrations.hf, then AutoModelForCausalLM"})
    elif c == "evaluate":
        from .evaluation import bits_per_byte, make_task, robustness_report, task_accuracy

        docs = read_documents(args.data)
        m = _model(args)
        show({"bits_per_byte": bits_per_byte(m, [t for _, t in docs], (args.seq_len,)),
              "tasks": {t: task_accuracy(m, make_task(t, 32)) for t in ("induction", "recall", "copy", "needle")},
              "robustness": robustness_report(m)})
    elif c == "generate":
        print(generate(_model(args), args.prompt, args.max_new_bytes,
                       temperature=args.temperature, top_p=args.top_p))
    elif c == "bench":
        from .evaluation import measure_efficiency

        show(measure_efficiency(_model(args), tuple(args.lengths)))
    elif c == "cost":
        config = _model(args).config
        length = args.context_bytes if config.model_type == "bitsformer_dense" else int(args.context_bytes / args.rho)
        show({"paper_illustration": worked_illustration(),
              "kv_cache_bytes_fp32": kv_cache_bytes(config, length)})
    elif c == "plan":
        rows = {size: plan(get_config(size)) for size in args.sizes}
        if args.gpus:
            for size, row in rows.items():
                row["training"] = training_estimate(get_config(size), args.train_bytes, num_gpus=args.gpus,
                                                    gpu_memory_gb=args.gpu_memory)
        show(rows)
    elif c == "sizes":
        for row in size_table():
            print(f"{row['size']:6s} {row['parameters']:>18,d} parameters  {row['layers']:>4d} layers  "
                  f"width {row['width']:>6d}")
    elif c == "ablations":
        from .evaluation.ablations import ablation_configs

        for exp, variants in ablation_configs(args.size).items():
            print(f"{exp:4s} {', '.join(variants)}")


if __name__ == "__main__":
    main()
