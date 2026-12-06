"""Images, audio and series through the paper's byte architecture. Run: python examples/byte_native.py"""
import math

import torch

import bitsformer as bf

torch.manual_seed(0)
g = torch.Generator().manual_seed(1)


def image(left):
    x = torch.rand(1, 8, 8, generator=g) * 0.2
    x[:, :, :4] += 0.7 if left else 0
    x[:, :4, :] += 0 if left else 0.7
    return x.clamp(0, 1)


labels = [i % 2 for i in range(64)]
ai = bf.ByteBitsformer("classify", "image", device="cpu")
ai.learn((torch.stack([image(y == 0) for y in labels]), ["left" if y == 0 else "top" for y in labels]),
         steps=250, quiet=True)
fresh = [i % 2 for i in range(20)]
score = ai.test((torch.stack([image(y == 0) for y in fresh]), ["left" if y == 0 else "top" for y in fresh]))
print("image test (chance 0.5):", score["right"])
print("what the model reads:", len(bf.to_bytes("image", image(True))[0]), "bytes;", bf.architecture_report(ai.model)["level"])

series = [math.sin(i / 3) + 0.3 * math.sin(i / 7) for i in range(400)]
fc = bf.ByteBitsformer("forecast", "series", device="cpu").learn(series[:300], steps=500, quiet=True)
print("forecast error:", round(fc.test(series[300:])["average_error"], 2))
