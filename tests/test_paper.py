"""Checks of the library against "A Byte from Everything", section by section."""
import json

import pytest
import torch

import bitsformer as bf
from bitsformer.evaluation.ablations import EXPERIMENT_TASKS, run_ablations
from bitsformer.evaluation.cost import count_parameters, matched_dense_config


def tiny(**kw):
    return bf.get_config("nano", image_size=16, image_patch_size=4, **kw)


def test_version_is_one():
    assert bf.__version__ == "0.1.0"


@pytest.mark.parametrize("task", sorted(bf.TASKS))
def test_every_model_type_uses_the_shared_global_model(task):
    extra = {"modalities": ["image", "text"], "output_type": "classification"} if task == "composed" else {}
    if task == "seq2seq-lm":
        extra["is_encoder_decoder"] = True
    model = bf.AutoForTask.from_config(task, tiny(**extra))
    assert bf.architecture_report(model)["global_model"]
    # paper 3.4: local layers with a global layer every G, the last one global
    from bitsformer.core.backbone import GlobalStack

    for stack in (m for m in model.modules() if isinstance(m, GlobalStack)):
        n = len(stack.layers)
        assert [layer.is_global for layer in stack.layers] == [model.config.is_global_layer(i, n) for i in range(n)]


def test_which_models_are_the_paper_architecture():
    level = lambda m: bf.architecture_report(m)["level"]
    assert level(bf.create("nano")) == "paper decoder"
    assert level(bf.BitsformerSeq2SeqLM(tiny(is_encoder_decoder=True))) == "paper encoder-decoder"
    assert level(bf.BitsformerForSequenceClassification(tiny())) == "byte encoder"
    assert level(bf.BitsformerForImageClassification(tiny())) == "shared core only"
    assert level(bf.BitsformerForImageToText(tiny())) == "shared core only"
    assert level(bf.build_model(["image", "text"], "text")) == "shared core only"
    assert level(bf.create("dense-nano")) == "not Bitsformer"


def test_stage_three_adds_memory_to_a_trained_model(tmp_path):
    model = bf.create("nano", patcher_type="fixed")
    model.save_pretrained(str(tmp_path))
    grown = bf.load(str(tmp_path), memory_mode="tiered")
    x = torch.randint(0, 256, (1, 64))
    with torch.no_grad():
        # inside the exact window nothing is compressed, so the output is unchanged
        assert torch.allclose(model.eval()(x).logits, grown(x).logits, atol=1e-5)
    old = dict(model.named_parameters())
    assert all(torch.equal(p, old[n]) for n, p in grown.named_parameters() if ".compressor." not in n)
    grown.save_pretrained(str(tmp_path / "t"))
    with pytest.raises(RuntimeError):                  # trained memory is never silently thrown away
        bf.load(str(tmp_path / "t"), memory_mode="none")
    with pytest.raises(RuntimeError):
        bf.load(str(tmp_path / "t"), num_hidden_layers=6)


@pytest.mark.parametrize("size", ["nano", "tiny", "small"])
def test_matched_baseline_has_matched_parameters(size):
    config = bf.get_config(size)
    ratio = count_parameters(matched_dense_config(config)) / count_parameters(config)
    assert abs(ratio - 1) < 0.01


def test_ablations_follow_stage_one_and_table_four(tmp_path):
    text = "the quick brown fox jumps over the lazy dog. " * 60
    args = bf.TrainingArguments(output_dir=str(tmp_path), max_steps=20, batch_size=4, warmup_steps=2,
                                learning_rate=3e-3, logging_steps=100)
    rows = run_ablations("nano", bf.ByteDataset([text], 64), [text], args, experiments=["A2", "A3"],
                         seeds=(0,), context_lengths=(64,))
    assert not [r for r in rows if "error" in r], rows
    assert (tmp_path / "patcher" / "final").is_dir()              # stage 1 ran
    assert all("tau" in r and "patcher_s" in r for r in rows)
    a3 = [r for r in rows if r["experiment"] == "A3"]
    assert EXPERIMENT_TASKS["A3"] == ("copy",) and all("copy_exact_match" in r for r in a3)


def test_run_record_has_what_section_3_9_lists(tmp_path):
    model = bf.create("nano", patcher_type="fixed")
    args = bf.TrainingArguments(output_dir=str(tmp_path), max_steps=2, batch_size=2, seq_len=64, warmup_steps=1,
                                logging_steps=1)
    bf.Trainer(model, args, bf.ByteDataset(["hello world " * 40], 64)).train()
    info = json.load(open(tmp_path / "final" / "run_info.json"))
    for key in ("num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads",
                "attention_window", "global_every", "ffn_hidden_size", "min_patch_len", "max_patch_len",
                "entropy_threshold", "patcher_hidden_size", "local_hidden_size"):
        assert key in info["config"], key
    assert info["head_dim"] and info["parameters"] and info["precision"] and info["software"]
    assert info["memory"]["kv_cache_bytes_estimate"] > 0
    assert info["history"][-1]["padding_fraction"] == 0.0
