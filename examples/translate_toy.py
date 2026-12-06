"""Encoder-decoder (paper 3.7) on a toy task: write the source digits in reverse."""
import random

import torch

import bitsformer as bf

torch.manual_seed(0)
rng = random.Random(0)
numbers = rng.sample(range(10000), 3100)                      # distinct, so the test set is unseen
pairs = [(f"{n:04d}", f"{n:04d}"[::-1]) for n in numbers]
train_pairs, test_pairs = pairs[100:], pairs[:100]
model = bf.BitsformerSeq2SeqLM(bf.get_config("nano", is_encoder_decoder=True, patcher_type="fixed",
                                             fixed_patch_len=1))
args = bf.TrainingArguments(output_dir="out/translate", max_steps=800, batch_size=32, learning_rate=1e-3,
                            warmup_steps=80, logging_steps=200)
bf.Trainer(model, args, bf.Seq2SeqCollator(train_pairs)).train()
tok = bf.ByteTokenizer()
correct = 0
for source, target in test_pairs:
    out = tok.decode(model.generate(torch.tensor([tok.encode(source)]), max_new_bytes=6)[0])
    correct += out == target
print(f"exact match on {len(test_pairs)} unseen numbers: {correct}/{len(test_pairs)}")
