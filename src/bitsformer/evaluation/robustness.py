from __future__ import annotations

import unicodedata

from ..patch.boundaries import patch_strings
from .metrics import bits_per_byte

SAMPLES = {
    "english": "The quick brown fox jumps over the lazy dog. " * 4,
    "tamil": "தமிழ் ஒரு செம்மொழி. நாங்கள் தமிழில் பேசுகிறோம். " * 2,
    "hindi": "भारत एक विशाल देश है। यहाँ कई भाषाएँ बोली जाती हैं। " * 2,
    "chinese": "今天天气很好，我们一起去公园散步。" * 4,
    "code": "def add(a, b):\n    return a + b\n\nfor i in range(10):\n    print(add(i, i))\n" * 2,
    "nfc": unicodedata.normalize("NFC", "café naïve résumé " * 6),
    "nfd": unicodedata.normalize("NFD", "café naïve résumé " * 6),
    "malformed": b"\xff\xfe\x00\x80 broken \xc3 utf8 \xed\xa0\x80 " * 4,
}


def robustness_report(model, samples=None) -> dict:
    """Bits per byte, mean patch size and exact reconstruction for each kind of input."""
    import torch

    report = {}
    body = getattr(model, "model", model)
    for name, sample in (samples or SAMPLES).items():
        data = sample.encode() if isinstance(sample, str) else sample
        row = {"bytes": len(data), "bits_per_byte": bits_per_byte(model, [data], (len(data),))[len(data)]}
        if hasattr(body, "patcher"):
            starts, _ = body.boundaries(torch.tensor([list(data)], device=model.device))
            pieces = patch_strings(data, starts[0].tolist())
            row["mean_patch_size"] = len(data) / len(pieces)
            row["reconstructs"] = b"".join(pieces) == data
        report[name] = row
    return report
