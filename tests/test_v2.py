import json

import pytest
import torch
from conftest import ids, make

import bitsformer as bf
from bitsformer.cli import main
from bitsformer.inference.generation import generate_ids
from bitsformer.vision.dense import box_iou
from bitsformer.core.moe import moe_loss


# ---------------------------------------------------------------- mixture of experts
@pytest.mark.parametrize("kw", [{}, {"memory_mode": "tiered"}, {"kv_mode": "mla"}])
def test_moe_is_causal_and_incremental(kw):
    model = make(num_experts=4, **kw).eval()
    x = ids(60)
    y = x.clone()
    y[0, 40:] = 120
    with torch.no_grad():
        full = model(x).logits
        assert torch.allclose(full[:, :40], model(y).logits[:, :40], atol=1e-9)
        state = model.new_cache()
        steps = torch.cat([model(x[:, i:i + 1], state=state).logits for i in range(60)], 1)
    assert torch.allclose(full, steps, atol=1e-8)


def test_moe_aux_loss_and_gradients():
    model = bf.create("nano", num_experts=4, experts_per_token=1).train()
    model.gradient_checkpointing_enable()
    x = ids(40, batch=2)
    out = model(x, labels=x)
    aux = moe_loss(model)
    assert float(aux) > 0
    (out.loss + aux).backward()
    router = [p.grad for n, p in model.named_parameters() if "router" in n]
    assert router and all(g is not None for g in router)
    assert moe_loss(model) == 0.0
    with pytest.raises(ValueError):
        bf.get_config("nano", num_experts=2, experts_per_token=3)


# ---------------------------------------------------------------- LoRA and 8-bit weights
def test_lora_starts_identical_trains_only_adapter_saves_and_merges(tmp_path):
    torch.manual_seed(0)
    model = bf.create("nano")
    model.save_pretrained(tmp_path / "base")
    x = ids(30)
    with torch.no_grad():
        before = model(x).logits
    trainable = bf.apply_lora(model, r=4)
    assert 0 < trainable < model.num_parameters() / 3
    with torch.no_grad():
        assert torch.allclose(before, model(x).logits)
    frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    data = bf.ByteDataset(["abcabc " * 50], 32)
    args = bf.TrainingArguments(output_dir=str(tmp_path / "run"), max_steps=6, batch_size=4,
                                learning_rate=1e-2, warmup_steps=1, save_steps=3)
    bf.Trainer(model, args, data).train()
    assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)
    model.eval()
    with torch.no_grad():
        tuned = model(x).logits
    assert not torch.allclose(before, tuned)
    again = bf.load_adapter(bf.load(str(tmp_path / "base")), str(tmp_path / "run" / "final"))
    with torch.no_grad():
        assert torch.allclose(again(x).logits, tuned, atol=1e-6)
        assert torch.allclose(bf.merge_lora(again)(x).logits, tuned, atol=1e-4)
    assert all(not isinstance(m, bf.training.LoRALinear) for m in again.modules())
    resumed = bf.load(str(tmp_path / "base"))
    bf.apply_lora(resumed, r=4)
    trainer = bf.Trainer(resumed, args, data)
    trainer.resume(str(tmp_path / "run" / "checkpoint-3"))
    assert trainer.step == 3


def test_lora_on_task_model_keeps_new_layers_trainable(tmp_path):
    model = bf.BitsformerForSequenceClassification(bf.get_config("nano"))
    bf.apply_lora(model, r=2)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    for name, _ in model.named_parameters():
        if name.startswith(("classifier", "bitsformer.up", "bitsformer.byte_layers", "bitsformer.norm")):
            assert name in trainable
    assert any(n.endswith(".a") for n in trainable)
    assert "bitsformer.source.global_model.layers.0.ffn.up.base.weight" not in trainable
    assert not any("patcher" in n for n in trainable)
    bf.save_adapter(model, str(tmp_path))
    fresh = bf.BitsformerForSequenceClassification(bf.get_config("nano"))
    fresh.load_state_dict({k.replace(".base", ""): v for k, v in model.state_dict().items()
                           if not k.endswith((".a", ".b"))})
    bf.load_adapter(fresh, str(tmp_path))
    with torch.no_grad():
        assert torch.allclose(fresh(ids(20)).logits, model.eval()(ids(20)).logits)


def test_int8_weights(tmp_path):
    torch.manual_seed(0)
    model = bf.create("nano")
    x = ids(50)
    with torch.no_grad():
        before = model(x).logits.log_softmax(-1)
    size = bf.model_nbytes(model)
    bf.quantize_weights(model)
    assert bf.model_nbytes(model) < 0.5 * size
    with torch.no_grad():
        after = model(x).logits
    assert (after.log_softmax(-1) - before).abs().max() < 0.1
    model.save_pretrained(tmp_path)
    again = bf.load(str(tmp_path))
    with torch.no_grad():
        assert torch.equal(again(x).logits, after)
    assert bf.generate(again, "hi", max_new_bytes=3)
    with pytest.raises(ValueError):
        bf.quantize_weights(again)


# ---------------------------------------------------------------- decoding and chat
def test_stream_matches_generate_and_handles_stop_and_utf8():
    torch.manual_seed(0)
    model = bf.create("nano")
    plain = generate_ids(model, torch.tensor([list(b"hello")]), max_new_bytes=20)[0, 5:]
    text = "".join(bf.stream(model, "hello", max_new_bytes=20))
    assert text == bf.ByteTokenizer().decode(plain)
    if len(text) > 4:
        cut = text[2:4]
        assert "".join(bf.stream(model, "hello", max_new_bytes=20, stop=cut)) == text[:text.find(cut)]
    assert len(bf.generate_many(model, ["a", "b"], max_new_bytes=3)) == 2
    with pytest.raises(ValueError):
        list(bf.stream(model, ""))


def test_beam_search():
    torch.manual_seed(0)
    model = bf.create("nano")
    with torch.no_grad():
        model.lm_head.weight.mul_(10)
    one = bf.beam_search(model, "abc", num_beams=1, max_new_bytes=10)[0][0]
    greedy = generate_ids(model, torch.tensor([list(b"abc")]), max_new_bytes=10)[0].tolist()
    assert one == greedy
    beams = bf.beam_search(model, "abc", num_beams=4, max_new_bytes=6, length_penalty=0.0)
    assert len(beams) == 4 and [s for _, s in beams] == sorted((s for _, s in beams), reverse=True)
    # each score is the true log-probability of that sequence
    for sequence, score in beams:
        x = torch.tensor([sequence])
        with torch.no_grad():
            logits = model(x).logits[0].float()
        logits[:, [256, 257, 259]] = float("-inf")
        true = logits.log_softmax(-1)[range(2, len(sequence) - 1), sequence[3:]].sum()
        assert float(true) == pytest.approx(score, abs=1e-3)


def test_chat_format_and_command_line(tmp_path, capsys):
    talk = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    batch = bf.ChatCollator()([{"messages": talk}])
    learned = batch["labels"][0][batch["labels"][0] >= 0].tolist()
    assert learned == [ord("y"), ord("o"), 258]
    with pytest.raises(ValueError):
        bf.ChatCollator()([{"messages": talk[:1]}])
    with pytest.raises(ValueError):
        bf.encode_chat([{"role": "robot", "content": "x"}])
    bf.create("nano").save_pretrained(tmp_path / "lm")
    data = tmp_path / "chat.jsonl"
    data.write_text("\n".join(json.dumps({"messages": talk}) for _ in range(8)))
    main(["finetune-chat", "--model", str(tmp_path / "lm"), "--data", str(data), "--lora", "4",
          "--max-steps", "3", "--batch-size", "2", "--output-dir", str(tmp_path / "ft")])
    main(["chat", "--model", str(tmp_path / "lm"), "--adapter", str(tmp_path / "ft" / "final"),
          "--message", "hi", "--max-new-bytes", "5"])
    main(["quantize", "--model", str(tmp_path / "lm"), "--output-dir", str(tmp_path / "q")])
    assert "bytes_after" in capsys.readouterr().out
    assert isinstance(bf.pipeline("chat", str(tmp_path / "q"))(talk[:1], max_new_bytes=3), str)


# ---------------------------------------------------------------- new model types
def test_vision_chat():
    torch.manual_seed(0)
    model = bf.AutoForTask.from_config("vision-chat", bf.get_config(
        "nano", image_size=16, image_patch_size=8, vision_stem="conv")).eval()
    images = torch.randn(1, 2, 3, 16, 16)
    ids_, _ = bf.encode_chat([{"role": "user", "content": "what?"}])
    x = torch.tensor([ids_])
    with torch.no_grad():
        a = model(images, x).logits
        b = model(images.flip(1), x).logits
    assert not torch.allclose(a, b)                      # image order matters
    assert isinstance(model.chat(images, [{"role": "user", "content": "hi"}], max_new_bytes=3), str)
    with pytest.raises(ValueError):
        model.encode(torch.randn(1, 5, 3, 16, 16))


def test_segmentation_and_detection():
    config = bf.get_config("nano", image_size=16, image_patch_size=4, num_labels=3)
    x = torch.randn(2, 3, 16, 8)
    seg = bf.BitsformerForImageSegmentation(config)
    out = seg(x, labels=torch.zeros(2, 16, 8, dtype=torch.long))
    assert out.logits.shape == (2, 3, 16, 8) and out.loss > 0
    det = bf.BitsformerForObjectDetection(config)
    boxes = torch.tensor([[[1, 0.5, 0.5, 0.2, 0.2], [-1, 0, 0, 0, 0]]] * 2)
    assert det(x, labels=boxes).loss > 0
    found = det.detect(x, threshold=0.0, iou=0.5)
    assert len(found) == 2 and all(len(d["box"]) == 4 for d in found[0])
    assert box_iou([0, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(1)
    assert box_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0


def test_speech_series_tabular_decision():
    c = bf.get_config("nano", audio_frame_size=16, frames_per_byte=2, series_channels=2, horizon=5,
                      state_dim=3, num_labels=4)
    tts = bf.BitsformerForTextToSpeech(c)
    assert tts.synthesize("abc").shape == (3 * 32,)
    x = torch.tensor([list(b"abcd")])
    assert tts(x, labels=torch.zeros(1, 128)).loss >= 0
    series = bf.BitsformerForTimeSeriesForecasting(c).eval()
    past = torch.randn(2, 19, 2)
    with torch.no_grad():
        a, b = series(past).logits, series(past * 10 + 3).logits
    assert a.shape == (2, 5, 2) and torch.allclose(a * 10 + 3, b, atol=1e-4)
    assert bf.BitsformerForTabular(c)(torch.randn(2, 3), labels=torch.tensor([0, 1])).loss > 0
    agent = bf.BitsformerForDecision(c).eval()
    r, s, act = torch.randn(1, 6), torch.randn(1, 6, 3), torch.randint(0, 4, (1, 6))
    with torch.no_grad():
        first = agent(r, s, act).logits
        later = act.clone()
        later[0, 3:] = (later[0, 3:] + 1) % 4
        assert torch.allclose(first[:, :4], agent(r, s, later).logits[:, :4], atol=1e-6)   # causal
    assert agent.act(r, s, act[:, :5]).shape == (1,)


def test_byte_media():
    image = torch.randint(0, 256, (3, 4, 5), dtype=torch.uint8)
    data = bf.image_to_bytes(image)
    assert torch.equal(torch.tensor(data, dtype=torch.uint8).reshape(4, 5, 3).permute(2, 0, 1), image)
    wave = torch.linspace(-1, 1, 100)
    assert (bf.bytes_to_audio(bf.audio_to_bytes(wave)) - wave).abs().max() < 0.03
    model = bf.create("nano")
    batch = bf.ByteMediaCollator()([("cat", data)])
    assert model(**batch).loss > 0
    assert bf.generate_image(model, "cat", (3, 2, 2)).shape == (3, 2, 2)


def test_vision_chat_image_tags_are_visible_next_to_features():
    from bitsformer import AutoForTask, get_config

    m = AutoForTask.from_config("vision-chat", get_config("nano", image_size=16, image_patch_size=4))
    assert m.image_index.std() > 0.5
