# Model types

Create any type with `bf.AutoForTask.from_config(task, bf.get_config(size, ...))`.
Load a saved one with `bf.load(folder)`.

| task | class | training data | pipeline |
|---|---|---|---|
| `causal-lm` | `BitsformerLM` | `ByteDataset` | `text-generation` |
| `seq2seq-lm` | `BitsformerForConditionalGeneration` | `Seq2SeqCollator` | `translation`, `summarization` |
| `masked-lm` | `BitsformerForMaskedLM` | `MaskedLMCollator` | `fill-mask` |
| `sequence-classification` | `BitsformerForSequenceClassification` | `ClassificationCollator` | `text-classification` |
| `token-classification` | `BitsformerForTokenClassification` | `TokenClassificationCollator` | `token-classification` |
| `question-answering` | `BitsformerForQuestionAnswering` | `QuestionAnsweringCollator` | `question-answering` |
| `multiple-choice` | `BitsformerForMultipleChoice` | `MultipleChoiceCollator` | `multiple-choice` |
| `sentence-embedding` | `BitsformerForSentenceEmbedding` | `EmbeddingCollator` | `sentence-similarity` |
| `encoder` | `BitsformerEncoderModel` | your own head | |
| `image-classification` * | `BitsformerForImageClassification` | `TensorDataset` | same name |
| `video-classification` * | `BitsformerForVideoClassification` | `TensorDataset` | same name |
| `audio-classification` * | `BitsformerForAudioClassification` | `TensorDataset` | same name |
| `image-to-text` * | `BitsformerForImageToText` | `caption_batch` | `image-to-text` |
| `video-to-text` * | `BitsformerForVideoToText` | `caption_batch` | `video-to-text` |
| `speech-to-text` * | `BitsformerForSpeechToText` | `caption_batch` | `automatic-speech-recognition` |
| `vision-chat` * | `BitsformerForVisionChat` | `ChatCollator` + images | `model.chat(images, messages)` |
| `image-segmentation` * | `BitsformerForImageSegmentation` | `TensorDataset` | call the model |
| `object-detection` * | `BitsformerForObjectDetection` | `TensorDataset` | `model.detect(images)` |
| `text-to-speech` * | `BitsformerForTextToSpeech` | `TensorDataset` | call the model |
| `time-series-forecasting` * | `BitsformerForTimeSeriesForecasting` | `TensorDataset` | call the model |
| `tabular` * | `BitsformerForTabular` | `TensorDataset` | call the model |
| `decision` * | `BitsformerForDecision` | `TensorDataset` | call the model |
| `composed` | `ComposedModel` (`bf.build_model`) | your tensors | call the model; see ARCHITECTURE.md |

\* Experimental and beyond the paper, which defers images, audio and video (section 1.3). Media types use
a linear or small convolutional front end in place of the byte patcher and local encoder.

Also: chat tuning on a causal model (`ChatCollator`, `finetune-chat`, `bf.chat`), mixture-of-experts layers
(`num_experts=4`), LoRA (`bf.apply_lora`), and byte-by-byte image or audio generation with a causal model
(`ByteMediaCollator`, `bf.generate_bytes`; only memorisation has been shown).

Reward model: sequence classification with `num_labels=1, problem_type="regression"`.
Preference tuning: `DPOTrainer` with `PreferenceCollator` on a causal model.

## Text example

```python
import bitsformer as bf

records = [{"text": "great film", "label": "pos"}, {"text": "awful film", "label": "neg"}]
names = ["neg", "pos"]
config = bf.get_config("nano", label_names=names, patcher_type="fixed")
model = bf.AutoForTask.from_config("sequence-classification", config)
data = bf.TaskDataset(records, bf.ClassificationCollator(names))
args = bf.TrainingArguments(output_dir="out/cls", max_steps=50, batch_size=2, learning_rate=1e-3,
                            warmup_steps=5)
bf.Trainer(model, args, data).train()
print(bf.pipeline("text-classification", "out/cls/final")("great film"))
```

## Fine-tune from your language model

```python
model = bf.BitsformerForSequenceClassification(config)   # same size as the language model
model.load_backbone("out/tiny/final")                    # patcher, local encoder, global model
```
The copied layers were trained causally and now run in both directions, so train further before judging.
Fine-tuning gains have not been measured.

## Command line (JSONL, one record per line)

```bash
bitsformer train-task --task sequence-classification --data reviews.jsonl --backbone out/tiny/final \
    --max-steps 2000 --lr 1e-4 --output-dir out/cls
bitsformer train-subword --preset dense-tiny --data texts/ --vocab-size 1024 --output-dir out/subword
```
Record shapes are in the collator docstrings (`bitsformer/training/collators.py`). Label names are read from the data.

## Media example

```python
config = bf.get_config("nano", num_labels=4, image_size=32, image_patch_size=8)
model = bf.BitsformerForImageClassification(config)
bf.Trainer(model, args, bf.TensorDataset(pixel_values=images, labels=labels)).train()   # (N,3,H,W), (N,)
```
Images: `(batch, channels, height, width)`. Video: `(batch, frames, channels, height, width)`.
Audio: `(batch, samples)`, raw waveform; resample and normalise it yourself. For batches of audio of
different lengths pass `attention_mask`. For captions add `**bf.caption_batch(texts)` to the batch.
There is no file loading; bring tensors.

## Your own model type

```python
class MyModel(bf.BitsformerForSequenceClassification):
    ...
bf.register_model(MyModel, "my-task")
```
Build on `BitsformerEncoderModel` (both directions) or `BitsformerModel` (causal).

## Toy results

`python examples/all_model_types.py` and `python examples/advanced_features.py` train the types on easy
made-up tasks with `nano` (one seed, CPU) and score unseen examples, except image generation, which only
repeats its training patterns. Scores are in the README. Video-to-text reached 0.61 or less at learning rate
2e-3 and 1.00 at 1e-3: sweep the learning rate. These tasks show that a type can learn, not how good it is on
real data. The bare encoder body has no toy check of its own.

## Not included

Instance or panoptic segmentation, diffusion-style image / audio / video generation, reinforcement learning
with an environment loop, graph and 3-D data (write an encoder), pretrained weights, and converters for other
libraries' checkpoints.
