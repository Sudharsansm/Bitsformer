import json
import os

import pytest
import torch
from conftest import ids, make

import bitsformer as bf
from bitsformer.cli import main
from bitsformer.evaluation import (TASKS, TaskData, bits_per_byte, check_gates, make_task,
                                   measure_efficiency, robustness_report, task_accuracy)
from bitsformer.inference.generation import generate_ids, speculative_generate

TEXT = "the cat sat on the mat. the dog sat on the log. " * 40


def test_easy_api_and_save_load(tmp_path):
    model = bf.create("nano")
    assert "".join(p.decode() for p in bf.patches(model, "Hello world")) == "Hello world"
    assert bf.generate(model, "Once", max_new_bytes=5).startswith("Once")
    model.save_pretrained(tmp_path / "m")
    again = bf.load(str(tmp_path / "m"))
    x = ids(40)
    with torch.no_grad():
        assert torch.allclose(model(x).logits, again(x).logits)
    body = bf.AutoModel.from_pretrained(str(tmp_path / "m"))
    assert isinstance(body, bf.BitsformerModel)
    assert bf.BitsformerForCausalLM is bf.BitsformerLM
    assert bf.pipeline("text-generation", model=str(tmp_path / "m"))("a", max_new_bytes=2)
    with pytest.raises(FileNotFoundError):
        bf.load(str(tmp_path / "nothing"))


def test_tokenizers():
    tok = bf.ByteTokenizer()
    for s in ["hello", "தமிழ்", "中文 🎉"]:
        assert tok.decode(tok.encode(s)) == s
    sub = bf.SubwordTokenizer.train([TEXT], 300)
    assert sub.decode(sub.encode(TEXT)) == TEXT and len(sub.encode(TEXT)) < len(TEXT)


def test_generation_matches_full_forward():
    model = make()
    prompt = ids(30)
    out = generate_ids(model, prompt, max_new_bytes=20, eos_token_id=None)
    with torch.no_grad():
        logits = model(out).logits[0].clone()
    logits[:, [256, 257, 259]] = float("-inf")
    assert torch.equal(logits[29:-1].argmax(-1), out[0, 30:])


@pytest.mark.parametrize("drafter", ["small_model", "patcher", "heads", "self"])
def test_speculative_greedy_equals_normal(drafter):
    model = make(multi_byte_heads=3)
    prompt = ids(20)
    plain = generate_ids(model, prompt, max_new_bytes=24, eos_token_id=None)
    draft = {"small_model": make(seed=3), "patcher": model.model.patcher, "heads": None, "self": model}[drafter]
    spec, stats = speculative_generate(model, prompt, draft_model=draft, max_new_bytes=24, eos_token_id=None)
    assert torch.equal(plain, spec)
    assert stats.new_bytes == 24
    if drafter == "self":
        assert stats.acceptance_rate == 1.0 and stats.target_calls < 24


def test_speculative_sampling_keeps_target_distribution():
    model, draft = make("dense-nano"), make("dense-nano", seed=5)
    with torch.no_grad():
        for m in (model, draft):
            m.lm_head.weight[:, :].mul_(8)
    prompt = ids(4)
    g = torch.Generator().manual_seed(0)
    n = 1500

    def second_bytes(fn):
        counts = torch.zeros(260)
        for _ in range(n):
            counts[int(fn()[0, -1])] += 1
        return counts / n

    kw = dict(max_new_bytes=2, temperature=1.0, top_k=4, eos_token_id=None, generator=g)
    a = second_bytes(lambda: generate_ids(model, prompt, **kw))
    b = second_bytes(lambda: speculative_generate(model, prompt, draft_model=draft, num_draft=2, **kw)[0])
    assert 0.5 * (a - b).abs().sum() < 0.1


def test_training_lowers_loss_and_keeps_patcher_frozen(tmp_path):
    torch.manual_seed(0)
    data = bf.ByteDataset([TEXT], 64)
    patcher = bf.Patcher(bf.get_config("nano").patcher_config())
    args = bf.TrainingArguments(output_dir=str(tmp_path / "p"), max_steps=30, batch_size=8, seq_len=64,
                                learning_rate=3e-3, warmup_steps=3, logging_steps=10)
    bf.Trainer(patcher, args, data).train()
    model = bf.create("nano")
    model.load_patcher(str(tmp_path / "p" / "final"))
    frozen = {k: v.clone() for k, v in model.model.patcher.state_dict().items()}
    args = bf.TrainingArguments(output_dir=str(tmp_path / "m"), max_steps=30, batch_size=8, learning_rate=1e-3,
                                warmup_steps=3, logging_steps=5, context_stages="48:15,96:15",
                                rope_scaling_stages="1,2", activation_checkpointing=True,
                                precision="bf16", label_smoothing=0.05, gradient_accumulation=2)
    result = bf.Trainer(model, args, data, data).train()
    assert result["history"][-1]["loss"] < result["history"][0]["loss"] - 0.3
    assert model.config.rope_scaling == 2
    for k, v in model.model.patcher.state_dict().items():
        assert torch.equal(v, frozen[k])
    info = json.load(open(tmp_path / "m" / "final" / "run_info.json"))
    assert info["parameters"] == model.num_parameters() and "torch" in info["software"]
    assert bf.load(str(tmp_path / "m" / "final")).config.rope_scaling == 2


def test_resume_is_exact(tmp_path):
    data = bf.ByteDataset([TEXT], 48)

    def run(folder, steps, resume=None):
        torch.manual_seed(0)
        model = bf.create("nano")
        args = bf.TrainingArguments(output_dir=str(tmp_path / folder), max_steps=8, batch_size=4,
                                    warmup_steps=2, save_steps=4)
        trainer = bf.Trainer(model, args, data)
        if resume:
            trainer.resume(resume)
        trainer.train()
        return model.state_dict()

    a = run("a", 8)
    b = run("b", 8, resume=str(tmp_path / "a" / "checkpoint-4"))
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)


def test_aux_losses_reach_the_compressor():
    model = make(memory_mode="tiered", multi_byte_heads=2)
    x = ids(60, batch=2)
    out = model(x, labels=x, retrieval_loss_weight=0.1)
    assert {"next_byte", "multi_byte", "retrieval"} <= set(out.aux_losses)
    out.loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if "compressor" in n]
    assert grads and any(g is not None and g.abs().sum() > 0 for g in grads)


def test_distillation(tmp_path):
    data = bf.ByteDataset([TEXT], 48)
    student, teacher = bf.create("nano"), bf.create("dense-nano")
    args = bf.TrainingArguments(output_dir=str(tmp_path), max_steps=3, batch_size=4, warmup_steps=1)
    trainer = bf.DistillationTrainer(student, teacher, args, data)
    trainer.train()
    assert trainer.teacher_seconds > 0


def test_encoder_decoder(tmp_path):
    torch.manual_seed(0)
    model = bf.BitsformerForConditionalGeneration(bf.get_config("nano", is_encoder_decoder=True)).double()
    src = ids(30)
    tgt = torch.cat([torch.tensor([[257]]), ids(12, seed=2)], 1)
    with torch.no_grad():
        full = model(src, tgt).logits
        enc = model.encode(src)
        state = model.new_cache()
        got = torch.cat([model(decoder_input_ids=tgt[:, i:i + 1], encoder_outputs=enc, state=state).logits
                         for i in range(tgt.shape[1])], 1)
        assert torch.allclose(full, got, atol=1e-8)
        # the whole source is visible: changing its last byte changes the first output
        other = src.clone()
        other[0, -1] = 120
        assert not torch.allclose(full[:, 0], model(other, tgt).logits[:, 0])
        # padding in a batch does not change results
        pairs = bf.Seq2SeqCollator([("abc", "x"), ("abcdefghij", "yz")])
        batch = pairs.collate(pairs.pairs)
        both = model(batch["input_ids"], batch["decoder_input_ids"], batch["attention_mask"]).logits
        alone = model(batch["input_ids"][:1, :3], batch["decoder_input_ids"][:1]).logits
        assert torch.allclose(both[0], alone[0], atol=1e-8)
    model.float()
    args = bf.TrainingArguments(output_dir=str(tmp_path), max_steps=20, batch_size=2, learning_rate=2e-3,
                                warmup_steps=2, logging_steps=5)
    history = bf.Trainer(model, args, pairs).train()["history"]
    assert history[-1]["loss"] < history[0]["loss"]
    assert model.generate(src, max_new_bytes=4).shape[0] == 1
    assert isinstance(bf.load(str(tmp_path / "final")), bf.BitsformerForConditionalGeneration)


def test_evaluation_tools():
    model = bf.create("nano")
    for name in TASKS:
        samples = make_task(name, 3, seed=1)
        assert all(len(data) == start + length for data, start, length in samples)
        assert 0 <= task_accuracy(model, samples)["byte_accuracy"] <= 1
    assert task_accuracy(model, make_task("copy", 1), generate=True)["exact_match"] in (0.0, 1.0)
    assert TaskData("recall").batch(4)["input_ids"].shape[0] == 4
    assert 7 < bits_per_byte(model, [TEXT], (128,))[128] < 9
    report = robustness_report(model)
    assert all(r["reconstructs"] for r in report.values())
    rows = measure_efficiency(model, (64,), new_bytes=3, repeats=1)
    assert rows[0]["kv_cache_bytes"] > 0
    good = check_gates([{"bpb": 2.0}] * 3, [{"bpb": 2.01}] * 3, {"bpb": ("max_increase", 0.05)})
    bad = check_gates([{"bpb": 2.0}] * 3, [{"bpb": 2.2}] * 3, {"bpb": ("max_increase", 0.05)})
    few = check_gates([{"bpb": 2.0}], [{"bpb": 2.0}], {"bpb": ("max_increase", 0.05)})
    assert (good["decision"], bad["decision"]) == ("go", "no-go") and few["decision"].startswith("inconclusive")


def test_every_ablation_runs(tmp_path):
    from bitsformer.evaluation.ablations import ablation_configs, run_ablations

    assert list(ablation_configs("nano")) == [f"A{i}" for i in range(12)]
    args = bf.TrainingArguments(output_dir=str(tmp_path), max_steps=2, batch_size=2, warmup_steps=1,
                                logging_steps=100)
    rows = run_ablations("nano", bf.ByteDataset([TEXT], 48), [TEXT], args, seeds=(0,), context_lengths=(64,),
                         task="lookback")
    assert len(rows) >= 24
    assert not [r for r in rows if "error" in r], [r for r in rows if "error" in r]


def test_command_line(tmp_path, capsys):
    corpus = tmp_path / "data"
    corpus.mkdir()
    for i in range(4):
        (corpus / f"{i}.txt").write_text(TEXT + str(i) * 50)
    small = ["--data", str(corpus), "--seq-len", "64", "--batch-size", "4", "--max-steps", "4"]
    main(["train-patcher", "--preset", "nano", *small, "--output-dir", str(tmp_path / "p")])
    patcher = str(tmp_path / "p" / "final")
    main(["calibrate", "--data", str(corpus), "--patcher", patcher, "--target", "3"])
    main(["train", "--preset", "nano", "--patcher", patcher, *small, "--output-dir", str(tmp_path / "m")])
    model = str(tmp_path / "m" / "final")
    main(["train", "--model", model, "--resume", model, *small[:-1], "6", "--output-dir", str(tmp_path / "m2")])
    for argv in (["generate", "--model", model, "--prompt", "the ", "--max-new-bytes", "5"],
                 ["patches", "--model", model, "--text", "hello"], ["info", "--model", model],
                 ["evaluate", "--model", model, "--data", str(corpus), "--seq-len", "64"],
                 ["bench", "--model", model, "--lengths", "64"], ["cost", "--model", model],
                 ["plan", "tiny", "large"], ["presets"], ["shapes"], ["ablations"]):
        main(argv)
    assert os.path.exists(os.path.join(model, "run_info.json"))
    assert "paper_illustration" in capsys.readouterr().out
