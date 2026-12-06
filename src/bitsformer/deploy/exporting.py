"""Export tensor-input models with ``torch.export``.

Text models are not exportable: patch cutting is a Python loop that depends on the data.
The exported graph has FIXED input shapes (those of the example).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _Logits(nn.Module):
    def __init__(self, model, names):
        super().__init__()
        self.model, self.names = model, names

    def forward(self, *values):
        return self.model(**dict(zip(self.names, values))).logits


def export_model(model, path: str | None = None, **example_inputs):
    """export_model(model, "m.pt2", image=x)  ->  torch.export.ExportedProgram"""
    if not example_inputs:
        raise ValueError("give one example tensor per input, e.g. pixel_values=x")
    names = list(example_inputs)
    if any(n in ("input_ids", "text", "decoder_input_ids") for n in names):
        raise ValueError("models that read or write bytes cannot be exported (data-dependent patching)")
    wrapper = _Logits(model.eval(), names).eval()
    with torch.no_grad():
        program = torch.export.export(wrapper, tuple(example_inputs[n] for n in names), strict=False)
    if path:
        torch.export.save(program, path)
    return program
