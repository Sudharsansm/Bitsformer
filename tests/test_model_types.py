import json

import pytest
import torch
from conftest import ids

import bitsformer as bf
from bitsformer.cli import main

TEXT_TASKS = ["sequence-classification", "token-classification", "question-answering",
              "masked-lm", "sentence-embedding", "encoder"]
KW = dict(attention_window=4, decoder_window=6, entropy_threshold=5.56, max_patch_len=5)


def build(task, **kw):
    torch.manual_seed(0)
    return bf.AutoForTask.from_config(task, bf.get_config("nano", **{**KW, **kw})).double().eval()


def outputs(task, model, x, mask=None):
    if task == "sentence-embedding":
        return [model(x, mask).embeddings]
    out = model(x, mask)
    if task == "question-answering":
        return [out.start_logits[:, :x.shape[1]], out.end_logits[:, :x.shape[1]]]
    if task == "encoder":
        return [out.last_hidden_state, out.pooled]
    return [out.logits]


@pytest.mark.parametrize("task", TEXT_TASKS)
@pytest.mark.parametrize("latents", [1, 2])
def test_padding_changes_nothing(task, latents):
    model = build(task, latents_per_patch=latents)
    short, long = ids(23), ids(57, seed=4)
    batch = torch.full((2, 57), 256)
    batch[0, :23], batch[1] = short, long
    mask = (batch != 256).long()
    with torch.no_grad():
        both = outputs(task, model, batch, mask)
        alone = outputs(task, model, short)
    for a, b in zip(both, alone):
        got = a[0, :23] if a.dim() >= 2 and a.shape[1] == 57 else a[0]
        assert torch.allclose(got, b[0], atol=1e-8)


def test_encoder_sees_both_directions():
    model = build("token-classification")
    x = ids(40)
    y = x.clone()
    y[0, -1] = 120
    with torch.no_grad():
        assert not torch.allclose(model(x).logits[0, 0], model(y).logits[0, 0])


@pytest.mark.parametrize("task", sorted(bf.TASKS))
def test_every_type_saves_and_reloads_as_itself(task, tmp_path):
    extra = {"is_encoder_decoder": True} if task == "seq2seq-lm" else {}
    if task == "composed":
        extra = {"modalities": ["image", "text"], "output_type": "classification"}
    model = bf.AutoForTask.from_config(task, bf.get_config("nano", num_labels=3, **extra))
    model.save_pretrained(tmp_path)
    for again in (bf.load(str(tmp_path)), bf.AutoForTask.from_pretrained(task, str(tmp_path))):
        assert type(again) is type(model)
        a, b = model.state_dict(), again.state_dict()
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert bf.AutoModel.from_pretrained(str(tmp_path)) is not None


def test_wrong_task_and_custom_registration(tmp_path):
    bf.create("nano").save_pretrained(tmp_path / "lm")
    with pytest.raises(ValueError, match="load_backbone"):
        bf.AutoForTask.from_pretrained("masked-lm", str(tmp_path / "lm"))

    class MyScorer(bf.BitsformerForSequenceClassification):
        pass

    bf.register_model(MyScorer, "my-scorer")
    MyScorer(bf.get_config("nano")).save_pretrained(tmp_path / "mine")
    assert type(bf.load(str(tmp_path / "mine"))) is MyScorer
    del bf.TASKS["my-scorer"]


def test_load_backbone_copies_language_model(tmp_path):
    lm = bf.create("nano", entropy_threshold=3.3)
    lm.save_pretrained(tmp_path)
    model = bf.BitsformerForSequenceClassification(bf.get_config("nano"))
    assert model.load_backbone(str(tmp_path)) > 20
    assert model.config.entropy_threshold == 3.3
    assert torch.equal(model.bitsformer.source.global_model.layers[0].ffn.up.weight,
                       lm.model.global_model.layers[0].ffn.up.weight)
    with pytest.raises(ValueError):
        bf.BitsformerForSequenceClassification(bf.get_config("tiny")).load_backbone(lm)


def test_collators():
    tags = bf.TokenClassificationCollator(["O", "CITY"])
    batch = tags([{"text": "in சென்னை now", "spans": [[3, 9, "CITY"]]}])
    labelled = batch["input_ids"][0][batch["labels"][0] == 1].tolist()
    assert bytes(labelled).decode() == "சென்னை"
    qa = bf.QuestionAnsweringCollator()([{"question": "who?", "context": "é Ravi ran", "answer": "Ravi",
                                          "answer_start": 2}])
    s, e = int(qa["start_positions"]), int(qa["end_positions"])
    assert bytes(qa["input_ids"][0, s:e + 1].tolist()) == b"Ravi"
    with pytest.raises(ValueError):
        bf.QuestionAnsweringCollator()([{"question": "q", "context": "abc", "answer": "z", "answer_start": 0}])
    mlm = bf.MaskedLMCollator(0.5)([{"text": "hello world"}])
    hidden = mlm["labels"] != -100
    assert (mlm["input_ids"][hidden] == bf.MASK_ID).all() and hidden.any()
    multi = bf.ClassificationCollator(["a", "b", "c"], "multi_label")([{"text": "x", "label": ["c", "a"]}])
    assert multi["labels"].tolist() == [[1.0, 0.0, 1.0]]


def test_problem_types():
    x = ids(12, batch=2)
    reg = bf.BitsformerForSequenceClassification(bf.get_config("nano", num_labels=1, problem_type="regression"))
    assert reg(x, labels=torch.tensor([0.1, 0.2])).loss.ndim == 0
    wrong = bf.BitsformerForSequenceClassification(bf.get_config("nano", problem_type="regression"))
    with pytest.raises(ValueError):
        wrong(x, labels=torch.tensor([0.1, 0.2]))
    multi = bf.BitsformerForSequenceClassification(bf.get_config("nano", num_labels=3, problem_type="multi_label"))
    assert multi(x, labels=torch.ones(2, 3)).loss > 0


def test_multiple_choice_and_dpo(tmp_path):
    model = bf.BitsformerForMultipleChoice(bf.get_config("nano"))
    batch = bf.MultipleChoiceCollator()([{"question": "q", "choices": ["a", "bb", "c"], "label": 1}] * 2)
    assert model(**batch).logits.shape == (2, 3)
    torch.manual_seed(0)
    lm = bf.create("nano")
    data = bf.TaskDataset([{"prompt": "say: ", "chosen": "yes", "rejected": "no"}], bf.PreferenceCollator())
    args = bf.TrainingArguments(output_dir=str(tmp_path), max_steps=15, batch_size=2, learning_rate=2e-3,
                                warmup_steps=2, logging_steps=5)
    history = bf.DPOTrainer(lm, args, data, beta=0.5).train()["history"]
    assert history[-1]["loss"] < history[0]["loss"]


@pytest.mark.parametrize("task,shape", [("image-classification", (3, 16, 24)),
                                        ("video-classification", (4, 3, 16, 16)),
                                        ("audio-classification", (1000,))])
def test_media_classification(task, shape):
    model = build(task, audio_frame_size=64)
    x = torch.randn(2, *shape, dtype=torch.double)
    with torch.no_grad():
        both = model(x).logits
        assert both.shape == (2, 2)
        assert torch.allclose(both[1], model(x[1:]).logits[0], atol=1e-8)


def test_audio_padding_and_bad_image():
    model = build("audio-classification", audio_frame_size=64)
    x = torch.randn(1, 640, dtype=torch.double)
    long = torch.cat([x, torch.zeros(1, 640, dtype=torch.double)], 1)
    mask = torch.cat([torch.ones(1, 640), torch.zeros(1, 640)], 1)
    with torch.no_grad():
        assert torch.allclose(model(x).logits, model(long, mask).logits, atol=1e-8)
    with pytest.raises(ValueError):
        build("image-classification")(torch.randn(1, 3, 20, 16, dtype=torch.double))


@pytest.mark.parametrize("task,shape", [("image-to-text", (3, 16, 16)), ("video-to-text", (2, 3, 16, 16)),
                                        ("speech-to-text", (960,))])
def test_media_to_text(task, shape):
    model = build(task, audio_frame_size=64)
    x = torch.randn(1, *shape, dtype=torch.double)
    batch = bf.caption_batch(["a red box"], ["what?"])
    assert batch["decoder_input_ids"].shape == batch["labels"].shape
    with torch.no_grad():
        enc = model.encode(x)
        full = model(decoder_input_ids=batch["decoder_input_ids"], encoder_outputs=enc).logits
        state = model.new_cache()
        step = [model(decoder_input_ids=batch["decoder_input_ids"][:, i:i + 1], encoder_outputs=enc,
                      state=state).logits for i in range(batch["decoder_input_ids"].shape[1])]
    assert torch.allclose(full, torch.cat(step, 1), atol=1e-8)
    assert model.generate(x, "what?", max_new_bytes=3).shape[0] == 1
    other = torch.randn_like(x)
    with torch.no_grad():
        changed = model(other, batch["decoder_input_ids"]).logits
        assert not torch.allclose(full, changed)


def test_every_text_pipeline():
    config = lambda **kw: bf.get_config("nano", **kw)
    make = lambda task, **kw: bf.AutoForTask.from_config(task, config(**kw))
    names = ["O", "X"]
    assert bf.pipeline("text-classification", make("sequence-classification", label_names=names))("hi")[0]["label"] in names
    assert isinstance(bf.pipeline("token-classification", make("token-classification", label_names=names))("héllo"), list)
    answer = bf.pipeline("question-answering", make("question-answering"))("who?", "Ravi ran home")
    assert answer["answer"]
    assert bf.pipeline("multiple-choice", make("multiple-choice"))("q", ["a", "b"])["index"] in (0, 1)
    assert len(bf.pipeline("fill-mask", make("masked-lm"))("h_llo")) >= 4
    sim = bf.pipeline("sentence-similarity", make("sentence-embedding"))
    assert sim("same text", "same text") == pytest.approx(1.0, abs=1e-5)
    assert bf.pipeline("translation", model="nano")("hi", max_new_bytes=2)[0]["generated_text"] is not None
    for task in ("image-to-text", "automatic-speech-recognition"):
        assert bf.pipeline(task, model="nano")


def test_command_line_tasks_and_subword(tmp_path, capsys):
    rows = [{"text": "good day", "label": "pos"}, {"text": "bad day", "label": "neg"}] * 10
    data = tmp_path / "c.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows))
    small = ["--seq-len", "64", "--batch-size", "4", "--max-steps", "3", "--val-fraction", "0.2"]
    bf.create("nano").save_pretrained(tmp_path / "lm")
    main(["train-task", "--task", "sequence-classification", "--data", str(data), *small,
          "--backbone", str(tmp_path / "lm"), "--output-dir", str(tmp_path / "cls")])
    model = bf.load(str(tmp_path / "cls" / "final"))
    assert model.config.label_names == ["neg", "pos"]
    tags = tmp_path / "t.jsonl"
    tags.write_text("\n".join(json.dumps({"text": "go Pune", "spans": [[3, 7, "CITY"]]}) for _ in range(6)))
    main(["train-task", "--task", "token-classification", "--data", str(tags), *small,
          "--preset", "nano", "--set", "patcher_type=fixed", "--output-dir", str(tmp_path / "tag")])
    corpus = tmp_path / "text"
    corpus.mkdir()
    for i in range(4):
        (corpus / f"{i}.txt").write_text("the cat sat on the mat. " * 30 + str(i) * 40)
    main(["train-subword", "--preset", "nano", "--data", str(corpus), *small, "--vocab-size", "300",
          "--output-dir", str(tmp_path / "sub")])
    out = capsys.readouterr().out
    assert "val_bits_per_byte" in out and "patches_seen" in out
