"""Does Bitsformer work on this device? Runs the main paths once and compares with the CPU."""
from __future__ import annotations

import tempfile
import time
import traceback

import torch

from ..core.devices import device_report, pick_device, synchronize


def check_device(device: str = "auto") -> dict:
    """{"device", "ok", "checks": {name: "ok" or the error}}. A few seconds; no data needed."""
    from ..core.presets import get_config
    from ..models.auto import AutoForTask, AutoLM
    from ..simple import Bitsformer

    target = pick_device(device)
    torch.manual_seed(0)
    text = torch.randint(32, 127, (2, 48))
    model = AutoLM.from_config(get_config("nano")).eval()
    with torch.no_grad():
        expected = model(text).logits

    def same_as_cpu():
        with torch.no_grad():
            got = model.to(target)(text.to(target)).logits.cpu()
        worst = float((got - expected).abs().max())
        assert worst < 1e-2, f"differs from the CPU by {worst:.4f}"

    def cached_generation():
        out = model.to(target).generate(text[:1].to(target), max_new_bytes=8, eos_token_id=None)
        assert out.shape[1] == 56

    def precision(kind):
        def run():
            from ..training.trainer import Trainer, TrainingArguments
            from ..training.data import ByteDataset

            with tempfile.TemporaryDirectory() as folder:
                args = TrainingArguments(output_dir=folder, max_steps=3, batch_size=2, seq_len=48, warmup_steps=1,
                                         precision=kind, device=str(target), logging_steps=100)
                trainer = Trainer(AutoLM.from_config(get_config("nano")), args,
                                  ByteDataset(["hello world " * 40], 48))
                trainer.log = lambda entry: None
                trainer.train()
        return run

    def variants():
        for change in ({"kv_mode": "mla"}, {"kv_cache_bits": 8}, {"memory_mode": "tiered", "memory_top_k": 2},
                       {"patcher_type": "surprisal"}, {"is_encoder_decoder": True}):
            config = get_config("nano", **change)
            kind = "seq2seq-lm" if change.get("is_encoder_decoder") else "causal-lm"
            m = AutoForTask.from_config(kind, config).to(target)
            x = text.to(target)
            loss = m(input_ids=x, decoder_input_ids=x, labels=x).loss if kind == "seq2seq-lm" \
                else m(x, labels=x).loss
            loss.backward()
            assert torch.isfinite(loss), change

    def media():
        for kind, values in (("image-classification", torch.rand(2, 3, 16, 16)),
                             ("audio-classification", torch.randn(2, 640))):
            m = AutoForTask.from_config(kind, get_config("nano", image_size=16, image_patch_size=4)).to(target)
            m(values.to(target), labels=torch.tensor([0, 1], device=target)).loss.backward()

    def easy_words():
        ai = Bitsformer("classify", device=str(target))
        data = [("good film", "yes"), ("bad film", "no")] * 4
        ai.learn(data, steps=3, quiet=True)
        ai.ask("good film")

    checks = {"same numbers as CPU": same_as_cpu, "writing with cache": cached_generation,
              "training fp32": precision("fp32"), "training bf16": precision("bf16"),
              "training fp16": precision("fp16"), "architecture variants": variants,
              "image and audio": media, "easy words": easy_words}
    results, began = {}, time.time()
    for name, run in checks.items():
        try:
            run()
            synchronize(target)
            results[name] = "ok"
        except Exception as error:
            results[name] = f"{type(error).__name__}: {error}"[:300]
            traceback.clear_frames(error.__traceback__)
    # fp16 on a CPU is a convenience, not something training depends on
    ok = all(v == "ok" for k, v in results.items() if not (k == "training fp16" and target.type == "cpu"))
    return {"device": str(target), "ok": ok, "checks": results, "seconds": round(time.time() - began, 1),
            "hardware": device_report()}
