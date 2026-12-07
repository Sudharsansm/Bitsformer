"""Classification, tagging, QA, choice, masked LM, embeddings."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.base import PreTrainedModel
from ..core.config import BitsformerConfig
from ..core.outputs import TaskOutput
from ..decoder.heads import _classification_loss
from ..encoder.bidirectional import BitsformerEncoderModel
from ..patch.patcher import Patcher


class _TaskModel(PreTrainedModel):
    config_class = BitsformerConfig

    def __init__(self, config: BitsformerConfig):
        super().__init__(config)
        self.bitsformer = BitsformerEncoderModel(config)

    def _head(self, in_dim, out_dim):
        layer = nn.Linear(in_dim, out_dim)
        nn.init.normal_(layer.weight, std=self.config.initializer_range)
        nn.init.zeros_(layer.bias)
        return layer

    def load_patcher(self, folder_or_model):
        source = folder_or_model if isinstance(folder_or_model, Patcher) else Patcher.from_pretrained(folder_or_model)
        self.bitsformer.patcher.load_state_dict(source.state_dict())
        self.bitsformer.set_patcher_frozen(True)

    def load_backbone(self, language_model):
        """Fine-tuning: copy the patcher, local encoder and global model from a trained BitsformerLM
        (object or folder). Returns the number of tensors copied."""
        from .language import BitsformerLM

        lm = language_model
        if isinstance(lm, str):
            lm = BitsformerLM.from_pretrained(lm)
        body = lm.model
        copied = 0
        parts = ((self.bitsformer.patcher, body.patcher), (self.bitsformer.source.encoder, body.encoder),
                 (self.bitsformer.source.global_model, body.global_model))
        for target, source in parts:
            own = target.state_dict()
            found = {k: v for k, v in source.state_dict().items() if k in own}
            bad = [k for k, v in found.items() if own[k].shape != v.shape]
            if bad or len(found) != len(own):
                raise ValueError(f"the language model does not match this configuration: {bad[:3]}")
            target.load_state_dict(found)
            copied += len(found)
        self.config.entropy_threshold = lm.config.entropy_threshold
        return copied


class BitsformerForSequenceClassification(_TaskModel):
    """One answer per text: classification, multi-label, regression or reward scoring."""

    def __init__(self, config):
        super().__init__(config)
        self.classifier = self._head(config.hidden_size, config.num_labels)

    def forward(self, input_ids, attention_mask=None, labels=None):
        out = self.bitsformer(input_ids, attention_mask)
        logits = self.classifier(out.pooled)
        loss = None if labels is None else _classification_loss(logits, labels, self.config.problem_type)
        return TaskOutput(loss=loss, logits=logits, num_patches=out.num_patches)


class BitsformerForTokenClassification(_TaskModel):
    """One label per byte: named entities, tagging. Label -100 is ignored."""

    def __init__(self, config):
        super().__init__(config)
        self.classifier = self._head(config.local_hidden_size, config.num_labels)

    def forward(self, input_ids, attention_mask=None, labels=None):
        out = self.bitsformer(input_ids, attention_mask)
        logits = self.classifier(out.last_hidden_state)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100)
        return TaskOutput(loss=loss, logits=logits, num_patches=out.num_patches)


class BitsformerForQuestionAnswering(_TaskModel):
    """Extractive QA: start and end byte of the answer inside "question SEP context"."""

    def __init__(self, config):
        super().__init__(config)
        self.span = self._head(config.local_hidden_size, 2)

    def forward(self, input_ids, attention_mask=None, start_positions=None, end_positions=None):
        out = self.bitsformer(input_ids, attention_mask)
        logits = self.span(out.last_hidden_state).float()
        if attention_mask is not None:
            logits = logits.masked_fill(~attention_mask.bool()[..., None], -1e9)
        start, end = logits[..., 0], logits[..., 1]
        loss = None
        if start_positions is not None:
            loss = (F.cross_entropy(start, start_positions) + F.cross_entropy(end, end_positions)) / 2
        return TaskOutput(loss=loss, start_logits=start, end_logits=end, num_patches=out.num_patches)


class BitsformerForMultipleChoice(_TaskModel):
    """input_ids: (batch, choices, length). labels: index of the right choice."""

    def __init__(self, config):
        super().__init__(config)
        self.score = self._head(config.hidden_size, 1)

    def forward(self, input_ids, attention_mask=None, labels=None):
        B, C, T = input_ids.shape
        mask = None if attention_mask is None else attention_mask.reshape(B * C, T)
        out = self.bitsformer(input_ids.reshape(B * C, T), mask)
        logits = self.score(out.pooled).reshape(B, C)
        loss = None if labels is None else F.cross_entropy(logits.float(), labels)
        return TaskOutput(loss=loss, logits=logits, num_patches=out.num_patches)


class BitsformerForMaskedLM(_TaskModel):
    """Guess hidden bytes using both sides (pretraining and fill-in). Hidden bytes have id MASK_ID."""

    def __init__(self, config):
        super().__init__(config)
        self.lm_head = self._head(config.local_hidden_size, config.vocab_size)

    def forward(self, input_ids, attention_mask=None, labels=None):
        out = self.bitsformer(input_ids, attention_mask)
        logits = self.lm_head(out.last_hidden_state)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100)
        return TaskOutput(loss=loss, logits=logits, num_patches=out.num_patches)


class BitsformerForSentenceEmbedding(_TaskModel):
    """Unit-length vectors for search and similarity, trained with (anchor, positive) pairs."""

    temperature = 0.05

    def __init__(self, config):
        super().__init__(config)
        self.projection = self._head(config.hidden_size, config.hidden_size)

    def embed(self, input_ids, attention_mask=None):
        pooled = self.bitsformer(input_ids, attention_mask).pooled
        return F.normalize(self.projection(pooled).float(), dim=-1)

    def forward(self, input_ids, attention_mask=None, positive_ids=None, positive_mask=None):
        a = self.embed(input_ids, attention_mask)
        loss = None
        if positive_ids is not None:                    # other rows of the batch are negatives
            b = self.embed(positive_ids, positive_mask)
            scores = a @ b.T / self.temperature
            target = torch.arange(len(a), device=a.device)
            loss = (F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target)) / 2
        return TaskOutput(loss=loss, embeddings=a)
