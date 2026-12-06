"""Audio classification."""
from __future__ import annotations

from ..vision.classification import _MediaClassifier


class BitsformerForAudioClassification(_MediaClassifier):
    kind, input_name = "audio", "input_values"

    def forward(self, input_values, attention_mask=None, labels=None):
        return self._run(input_values, attention_mask, labels)
