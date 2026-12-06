# Bitsformer in easy words

Bitsformer is a framework for building small AI models on your own data. It runs on top of PyTorch.

## 1. Install

Unzip, open the folder, and run:

```bash
pip install -e .
```

## 2. Five words

| word | meaning |
|---|---|
| `learn` | teach the model with examples |
| `ask` | get an answer |
| `test` | check it on examples it has not seen |
| `save` | keep it in a folder |
| `load` | open it again |

## 3. First model

```python
import bitsformer as bf

examples = [("great film", "happy"), ("awful film", "unhappy"),
            ("great meal", "happy"), ("awful meal", "unhappy")] * 4

ai = bf.Bitsformer("classify")
ai.learn(examples)
print(ai.ask("great song"))
ai.save("my_ai")

ai = bf.Bitsformer.load("my_ai")
print(ai.ask("awful day", sure=True))
```

Four sentences only show how the calls work. A useful model needs many more, all different.
A new model knows nothing: it learns only from what you give it.

## 4. Pick a task

| task | what you give to `learn` | how you `ask` | you get |
|---|---|---|---|
| `write` | list of texts, or a text file / folder | `ask("Once")` | longer text |
| `chat` | list of `(question, answer)` | `ask("question")` | answer |
| `translate` | list of `(input, output)` | `ask("text")` | text |
| `classify` | list of `(text, label)` | `ask("text")` | label |
| `answer` | list of `(question, passage, answer)` | `ask("question", "passage")` | words from the passage |
| `similar` | list of `(text, same meaning)` | `ask("text", "other")` | score, higher = closer |
| `image` | `(images, labels)` | `ask(image)` | label |
| `audio` | `(waveforms, labels)` | `ask(waveform)` | label |
| `caption` | `(images, texts)` | `ask(image)` | text |
| `forecast` | list of numbers | `ask(recent_numbers)` | next numbers |
| `table` | `(rows, labels)` | `ask(row)` | label |

`bf.tasks()` prints this list. Images are tensors `(number, channels, height, width)`, waveforms
`(number, samples)`. Bitsformer does not open picture or sound files: load them with another tool first.

## 5. Useful settings

```python
ai = bf.Bitsformer("translate", patches="fixed", fixed_patch_len=1)   # when every letter must be exact
ai = bf.Bitsformer("write", size="tiny")                              # a bigger model (slow without a GPU)
ai.learn(["some text to learn from. " * 20], steps=50, batch_size=8, speed=3e-4)
```

* `steps`: how long to learn. More steps, more learning.
* `speed`: the learning rate. If it does not learn, try 3e-4 and 1e-3.
* `patches`: `"adaptive"` (default, as in the paper) cuts text where it becomes hard to predict.
* Call `learn` again to keep learning.

## 6. From the terminal, without writing Python

```bash
bitsformer tasks
bitsformer learn classify reviews.csv --save my_ai     # first line of the file is a header
bitsformer ask my_ai "great film"
```

For text tasks only.

## 7. Check it honestly

Keep some examples aside and use `ai.test(them)`. `right` is the share of correct answers.
`write` gives bits per byte and `forecast` gives average error: for both, lower is better.

## 8. What to expect

`python examples/simple.py` runs all eleven tasks on made-up, very easy data (one run each, 2-core CPU):

| task | result |
|---|---|
| write (repeats three sentences) | 0.02 bits per byte |
| chat (remembers 10 facts, asked the same questions) | 1.00 right |
| translate (reverse 4 digits) | 0.74 adaptive, 0.96 fixed 2-byte, 1.00 fixed 1-byte |
| classify | 0.95 |
| answer | 0.56 to 1.00 depending on the random seed |
| similar | 1.00 |
| image, audio, caption | 1.00 |
| forecast (a clean wave) | error 0.008 |
| table | 0.995 |

Results change with the random seed and the data drawn. If a score is poor, try `learn(..., seed=1)`, more
steps or another `speed`.

These show the calls work and the models can learn. They do not show how good Bitsformer is on real data.

Choose hardware with `bf.Bitsformer("classify", device="auto")`. Only CPU has been tested: see
[HARDWARE.md](HARDWARE.md).

## 9. When you need more

`ai.model` is the full model. Training stages, memory, evaluation, LoRA, export and serving are in
[GUIDE.md](GUIDE.md). Building your own model type is in [ARCHITECTURE.md](ARCHITECTURE.md). How close
each part is to the paper is in [PAPER_COMPLIANCE.md](PAPER_COMPLIANCE.md).
