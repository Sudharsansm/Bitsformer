"""The easy-words front door."""
import pytest
import torch

import bitsformer as bf
from bitsformer.cli import main

PICS = torch.rand(12, 3, 16, 16)
NAMES = ["a", "b"] * 6
PAIRS = [("hello there", "yes"), ("go away now", "no")] * 4

CASES = {                      # task: (data, question)
    "write": (["the quick brown fox jumps over the lazy dog. " * 10], ("the ",)),
    "chat": (PAIRS, ("hello there",)),
    "translate": (PAIRS, ("hello there",)),
    "classify": (PAIRS, ("hello",)),
    "answer": ([("who?", "ann ran", "ann"), ("what?", "bob sat", "sat")], ("who?", "ann ran")),
    "similar": (PAIRS, ("hello", "hi")),
    "image": ((PICS, NAMES), (PICS[0],)),
    "audio": ((torch.randn(12, 640), NAMES), (torch.randn(640),)),
    "caption": ((PICS, NAMES), (PICS[0],)),
    "forecast": ([float(i % 7) for i in range(60)], ([float(i % 7) for i in range(40)],)),
    "table": (([[1.0, 2.0], [3.0, 4.0]] * 4, NAMES[:8]), ([1.0, 2.0],)),
}


def test_every_task_is_covered():
    assert set(CASES) == set(bf.simple.TASKS)


@pytest.mark.parametrize("task", sorted(CASES))
def test_learn_ask_test_save_load(task, tmp_path):
    data, question = CASES[task]
    ai = bf.Bitsformer(task).learn(data, steps=3, batch_size=4, quiet=True)
    answer = ai.ask(*question, length=5)
    score = ai.test(data)
    assert all(v == v for v in score.values())                      # no NaN
    ai.save(str(tmp_path))
    again = bf.Bitsformer.load(str(tmp_path))
    assert again.ask(*question, length=5) == answer
    again.learn(data, steps=2, batch_size=4, quiet=True)            # learning can continue
    # every task still stands on the shared Bitsformer global model
    assert bf.architecture_report(ai.model)["global_model"]


def test_adaptive_patching_is_the_default_and_follows_stage_one():
    ai = bf.Bitsformer("classify").learn(PAIRS, steps=2, quiet=True)
    assert ai.model.config.patcher_type == "entropy" and ai.model.config.freeze_patcher
    assert bf.Bitsformer("classify", patches="fixed").learn(PAIRS, steps=2, quiet=True) \
        .model.config.patcher_type == "fixed"


@pytest.mark.parametrize("task,data,words", [
    ("nothing", None, "unknown task"), ("classify", [("a", "x"), ("b", "x")], "two different"),
    ("classify", ["just text"], "needs"), ("answer", [("q", "passage", "missing")], "written in its passage"),
    ("image", (PICS, NAMES[:3]), "answers"), ("forecast", [1.0, 2.0, 3.0], "at least"),
])
def test_mistakes_are_explained(task, data, words):
    with pytest.raises(ValueError, match=words):
        bf.Bitsformer(task).learn(data, steps=1, quiet=True)


def test_ask_before_learning_and_new_labels():
    with pytest.raises(RuntimeError, match="teach it first"):
        bf.Bitsformer("classify").ask("x")
    ai = bf.Bitsformer("classify").learn(PAIRS, steps=1, quiet=True)
    with pytest.raises(ValueError, match="new labels"):
        ai.learn([("a", "maybe"), ("b", "yes")], steps=1, quiet=True)


def test_easy_commands(tmp_path, capsys):
    data = tmp_path / "reviews.csv"
    data.write_text("text,label\n" + "".join(f"{q},{a}\n" for q, a in PAIRS))
    folder = str(tmp_path / "ai")
    main(["learn", "classify", str(data), "--save", folder, "--steps", "3"])
    capsys.readouterr()
    main(["ask", folder, "hello there"])
    assert capsys.readouterr().out.strip() in ("yes", "no")
    main(["tasks"])
    assert "translate" in capsys.readouterr().out
