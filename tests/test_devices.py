"""Hardware handling. Only a CPU is present here, so device mistakes are caught in another way: with
PyTorch's default device set to "meta", any tensor that the library creates without saying where it
belongs lands on "meta" and clashes with the CPU model, as it would clash with a model on a GPU."""
import pytest
import torch

import bitsformer as bf
from bitsformer.cli import main


def cfg(**kw):
    return bf.get_config("nano", image_size=16, image_patch_size=4, **kw)


TEXT = torch.randint(32, 127, (2, 40))
ONES = torch.ones_like(TEXT)
IMG, AUD = torch.rand(2, 3, 16, 16), torch.randn(2, 640)
VID = torch.rand(2, 3, 3, 16, 16)
Y = torch.tensor([0, 1])
DEC = torch.randint(32, 127, (2, 6))

TASK_INPUTS = {
    "causal-lm": dict(input_ids=TEXT, labels=TEXT),
    "seq2seq-lm": dict(input_ids=TEXT, decoder_input_ids=DEC, labels=DEC),
    "encoder": dict(input_ids=TEXT),
    "masked-lm": dict(input_ids=TEXT, labels=TEXT),
    "sequence-classification": dict(input_ids=TEXT, attention_mask=ONES, labels=Y),
    "token-classification": dict(input_ids=TEXT, labels=TEXT % 2),
    "question-answering": dict(input_ids=TEXT, start_positions=Y, end_positions=Y),
    "multiple-choice": dict(input_ids=TEXT.reshape(1, 2, 40), labels=torch.tensor([0])),
    "sentence-embedding": dict(input_ids=TEXT, positive_ids=TEXT),
    "text-to-speech": dict(input_ids=TEXT, labels=torch.randn(2, 40 * 640)),
    "image-classification": dict(pixel_values=IMG, labels=Y),
    "image-segmentation": dict(pixel_values=IMG, labels=torch.zeros(2, 16, 16, dtype=torch.long)),
    "object-detection": dict(pixel_values=IMG, labels=torch.tensor([[[0, .5, .5, .2, .2]]] * 2)),
    "video-classification": dict(pixel_values=VID, labels=Y),
    "audio-classification": dict(input_values=AUD, labels=Y),
    "image-to-text": dict(pixel_values=IMG, decoder_input_ids=DEC, labels=DEC),
    "video-to-text": dict(pixel_values=VID, decoder_input_ids=DEC, labels=DEC),
    "speech-to-text": dict(input_values=AUD, decoder_input_ids=DEC, labels=DEC),
    "vision-chat": dict(pixel_values=IMG[:, None], decoder_input_ids=DEC, labels=DEC),
    "time-series-forecasting": dict(past_values=torch.randn(2, 32, 1), labels=torch.randn(2, 16, 1)),
    "tabular": dict(features=torch.randn(2, 4), labels=Y),
    "decision": dict(returns=torch.randn(2, 5), states=torch.randn(2, 5, 4), actions=TEXT[:, :5] % 2,
                     labels=TEXT[:, :5] % 2),
    "composed": dict(image=IMG, text=TEXT, labels=Y),
}


def test_every_task_is_listed():
    assert set(TASK_INPUTS) == set(bf.TASKS)


@pytest.mark.parametrize("task", sorted(TASK_INPUTS))
def test_no_tensor_is_made_on_the_wrong_device(task):
    extra = {"modalities": ["image", "text"], "output_type": "classification"} if task == "composed" else {}
    if task == "seq2seq-lm":
        extra["is_encoder_decoder"] = True
    model = bf.AutoForTask.from_config(task, cfg(**extra))
    with torch.device("meta"):
        out = model(**TASK_INPUTS[task])
        if out.loss is not None:
            out.loss.backward()
            assert out.loss.device.type == "cpu"


@pytest.mark.parametrize("change", [{}, {"kv_mode": "mla"}, {"kv_cache_bits": 8}, {"patcher_type": "surprisal"},
                                    {"memory_mode": "tiered", "memory_top_k": 2}])
def test_generation_keeps_to_the_model_device(change):
    model = bf.create("nano", **change)
    x = TEXT[:1].repeat(1, 4)
    with torch.device("meta"):
        out = model.generate(x, max_new_bytes=6, eos_token_id=None)
    assert out.device.type == "cpu" and out.shape[1] == x.shape[1] + 6


def test_picking_devices():
    assert bf.pick_device("cpu").type == "cpu" and bf.available_devices()[-1] == "cpu"
    assert bf.pick_device("auto").type == bf.available_devices()[0]
    with pytest.raises(ValueError, match="unknown device"):
        bf.pick_device("abacus")
    for kind in ("cuda", "xpu", "mps", "tpu"):
        if kind not in bf.available_devices():
            with pytest.raises(RuntimeError, match="not available here"):
                bf.pick_device(kind)
    with pytest.raises(ValueError, match="precision"):
        bf.Trainer(bf.create("nano"), bf.TrainingArguments(precision="fp8"), None)


def test_self_check_and_commands(capsys):
    result = bf.check_device("cpu")
    assert result["ok"], result["checks"]
    main(["devices"])
    assert "cpu" in capsys.readouterr().out


def _train(tmp_path, callbacks, steps=40, **kw):
    model = bf.create("nano", patcher_type="fixed")
    args = bf.TrainingArguments(output_dir=str(tmp_path), max_steps=steps, batch_size=2, seq_len=32,
                                warmup_steps=1, logging_steps=2, device="cpu", **kw)
    data = bf.ByteDataset(["hello world " * 30], 32)
    trainer = bf.Trainer(model, args, data, data, callbacks=callbacks)
    trainer.log = lambda entry: None
    trainer.train()
    return trainer


def test_early_stopping_and_csv_log(tmp_path):
    never_better = bf.EarlyStopping(monitor="loss", patience=2, min_delta=1e9)
    trainer = _train(tmp_path, [never_better, bf.CSVLogger(str(tmp_path / "log.csv"))])
    assert trainer.step == 6                       # first value is "best", then two without improvement
    rows = (tmp_path / "log.csv").read_text().splitlines()
    assert rows[0] == "step,name,value" and any(",loss," in r for r in rows)


def test_early_stopping_brings_back_the_best_weights(tmp_path):
    class Wreck(bf.Callback):
        def on_log(self, trainer, entry):
            if trainer.step == 4:
                self.good = trainer.model.lm_head.weight.detach().clone()
                with torch.no_grad():
                    trainer.model.lm_head.weight.add_(100.0)

    class Fake(bf.EarlyStopping):                   # "best" at step 4, taken before the damage
        def on_log(self, trainer, entry):
            self._check(trainer, {"loss": {2: 3.0, 4: 1.0}.get(trainer.step, 2.0)})

    wreck = Wreck()
    trainer = _train(tmp_path, [Fake(monitor="loss", patience=1), wreck])
    assert torch.equal(trainer.model.lm_head.weight, wreck.good)


def test_easy_words_take_a_device_and_callbacks(tmp_path):
    ai = bf.Bitsformer("classify", device="cpu")
    ai.learn([("a b", "x"), ("c d", "y")] * 4, steps=5, quiet=True, precision="bf16",
             callbacks=[bf.CSVLogger(str(tmp_path / "l.csv"))])
    ai.save(str(tmp_path / "ai"))
    assert bf.Bitsformer.load(str(tmp_path / "ai"), device="cpu").device.type == "cpu"
