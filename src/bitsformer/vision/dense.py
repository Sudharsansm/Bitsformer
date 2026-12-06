"""Segmentation and object detection."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.base import PreTrainedModel
from ..core.config import BitsformerConfig
from ..core.outputs import TaskOutput
from ..decoder.heads import _init
from ..encoder.media import media_encoder


class _ImageModel(PreTrainedModel):
    config_class = BitsformerConfig

    def __init__(self, config, outputs_per_cell: int):
        super().__init__(config)
        self.media = media_encoder(config, "image")
        self.head = nn.Linear(config.hidden_size, outputs_per_cell)
        _init(self, config.initializer_range)

    def _cells(self, pixel_values):
        latents, _ = self.media(pixel_values)
        p = self.config.image_patch_size
        rows, cols = pixel_values.shape[-2] // p, pixel_values.shape[-1] // p
        return self.head(latents).reshape(pixel_values.shape[0], rows, cols, -1)


class BitsformerForImageSegmentation(_ImageModel):
    """A class for every pixel. labels: (B, H, W), -100 ignored."""

    def __init__(self, config):
        super().__init__(config, config.num_labels * config.image_patch_size ** 2)

    def forward(self, pixel_values, labels=None):
        cells = self._cells(pixel_values)
        B, rows, cols, _ = cells.shape
        p, K = self.config.image_patch_size, self.config.num_labels
        logits = cells.reshape(B, rows, cols, K, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, K, rows * p, cols * p)
        loss = None if labels is None else F.cross_entropy(logits.float(), labels, ignore_index=-100)
        return TaskOutput(loss=loss, logits=logits)


class BitsformerForObjectDetection(_ImageModel):
    """At most one object per image patch (the patch holding its centre).

    labels: (B, M, 5) rows [class, centre_x, centre_y, width, height], coordinates in 0..1,
    class -1 for unused rows. num_labels = number of object classes."""

    def __init__(self, config):
        super().__init__(config, 1 + config.num_labels + 4)

    def forward(self, pixel_values, labels=None):
        cells = self._cells(pixel_values).float()
        loss = None if labels is None else self._loss(cells, labels)
        return TaskOutput(loss=loss, logits=cells)

    def _loss(self, cells, labels):
        B, rows, cols, _ = cells.shape
        K = self.config.num_labels
        objects = torch.zeros(B, rows, cols, device=cells.device)
        classes = torch.zeros(B, rows, cols, dtype=torch.long, device=cells.device)
        boxes = torch.zeros(B, rows, cols, 4, device=cells.device)
        for b in range(B):
            for cls, x, y, w, h in labels[b].tolist():
                if cls < 0:
                    continue
                c, r = min(int(x * cols), cols - 1), min(int(y * rows), rows - 1)
                objects[b, r, c], classes[b, r, c] = 1.0, int(cls)
                boxes[b, r, c] = torch.tensor([x * cols - c, y * rows - r, w, h], device=cells.device)
        positive = objects.bool()
        loss = F.binary_cross_entropy_with_logits(cells[..., 0], objects)
        if positive.any():
            loss = loss + F.cross_entropy(cells[..., 1:1 + K][positive], classes[positive])
            loss = loss + 5 * F.l1_loss(cells[..., 1 + K:][positive].sigmoid(), boxes[positive])
        return loss

    @torch.no_grad()
    def detect(self, pixel_values, threshold: float = 0.5, iou: float = 0.5):
        """Per image: [{"label": int, "score": float, "box": [x0, y0, x1, y1]}] in 0..1."""
        self.eval()
        cells = self(pixel_values.to(self.device)).logits
        B, rows, cols, _ = cells.shape
        K = self.config.num_labels
        results = []
        for b in range(B):
            found = []
            probs = cells[b, ..., 0].sigmoid()
            for r, c in (probs >= threshold).nonzero().tolist():
                x, y, w, h = cells[b, r, c, 1 + K:].sigmoid().tolist()
                cx, cy = (c + x) / cols, (r + y) / rows
                found.append({"label": int(cells[b, r, c, 1:1 + K].argmax()), "score": float(probs[r, c]),
                              "box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]})
            keep = []                                   # non-maximum suppression per class
            for d in sorted(found, key=lambda d: -d["score"]):
                if all(d["label"] != k["label"] or box_iou(d["box"], k["box"]) < iou for k in keep):
                    keep.append(d)
            results.append(keep)
        return results


def box_iou(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    area = lambda x: max(0.0, x[2] - x[0]) * max(0.0, x[3] - x[1])
    return inter / max(area(a) + area(b) - inter, 1e-9)
