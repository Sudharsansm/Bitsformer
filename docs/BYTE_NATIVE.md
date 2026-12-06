# Every kind of data through the paper's architecture

`bf.ByteBitsformer` writes any data out as bytes ("a byte from everything") and lets the paper's own model read
it: patcher, local encoder, global model with local windows and, for writing, the local decoder. The model has
nothing image-, audio- or table-specific inside.

```python
import bitsformer as bf

ai = bf.ByteBitsformer("classify", "image")            # task, kind
ai.learn((images, labels), steps=300)                   # images (N, C, H, W) or (N, H, W)
ai.ask(one_image); ai.test((images, labels)); ai.save("folder")
ai = bf.ByteBitsformer.load("folder")
```

| task | kinds | learn() takes | ask() gives | model underneath |
|---|---|---|---|---|
| `classify` | image video audio series table | (inputs, labels) | label | byte encoder |
| `describe` | image video audio series table | (inputs, texts) | text | paper decoder |
| `make` | image video audio | (texts, signals) | signal | paper decoder |
| `forecast` | series | numbers | next numbers | paper decoder |
| `segment` | image | (images, masks) | mask | byte encoder |

`patches="fixed"` (default, 4 bytes) or `"adaptive"` (a patcher is trained on your bytes first, as in paper 5.2).
`bf.to_bytes(kind, value)` and `bf.from_bytes(...)` show exactly what the model reads.

## Toy results (one seed, CPU, made-up tiny tasks)

| check | score | note |
|---|---|---|
| 8x8 image, left or top bright | 0.85 | chance 0.5 |
| sine frequency, 64 samples | 0.90 | chance 0.5 |
| table, first column above 0 | 0.83 | chance 0.5; weaker than the tensor model |
| caption bright / dark image | 1.00 | |
| make a wave from a word | error 0.003 | a different wave: 0.71 |
| forecast a sum of sine waves | error 0.29 | repeating the last value: 1.32 |
| segment a bright square | 1.00 | all-background: 0.75 |
| adaptive patcher, audio | 1.00 | |
| 3-frame video, direction of motion | **0.55** | stayed near chance |

## Limits

* Numbers become 8-bit bytes, so precision is limited.
* Long data is a long byte string (a 32x32 colour image is 3072 bytes). Practical for **small** signals. The
  older tensor models (`AutoModelForImageClassification` and others) stay for larger inputs, and are not the
  paper's architecture.
* Object detection, text-to-speech with a trained vocoder and decision models have no byte version.
* `describe`/`make` writing is slow on long outputs (one byte at a time).
* Nothing compares this with the tensor models on real data; no GPU run.
