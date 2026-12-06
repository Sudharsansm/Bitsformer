"""Direct preference optimisation (paper 5.2 stage 4).

The paper asks for a capable supervised model, a safety evaluation and a baseline before
this stage. Those are yours to provide; this only implements the training step."""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from .trainer import Trainer


def answer_log_prob(logits, ids, mask):
    """Sum of log p(answer bytes). mask[:, t] = 1 where ids[:, t] belongs to the answer."""
    logp = F.log_softmax(logits[:, :-1].float(), -1)
    picked = logp.gather(-1, ids[:, 1:, None].clamp_max(logits.shape[-1] - 1)).squeeze(-1)
    return (picked * mask[:, 1:]).sum(-1)


class DPOTrainer(Trainer):
    def __init__(self, model, args, train_data, reference=None, beta: float = 0.1, **kwargs):
        super().__init__(model, args, train_data, **kwargs)
        self.reference = (reference or copy.deepcopy(model)).to(self.device).eval()
        for p in self.reference.parameters():
            p.requires_grad_(False)
        self.beta = beta

    def compute_loss(self, module, batch):
        # one forward for both answers, so distributed training sees a single call
        c, r = batch["chosen_ids"], batch["rejected_ids"]
        width = max(c.shape[1], r.shape[1])
        grow = lambda x, value: F.pad(x, (0, width - x.shape[1]), value=value)
        ids = torch.cat([grow(c, 256), grow(r, 256)])
        mask = torch.cat([grow(batch["chosen_mask"], 0), grow(batch["rejected_mask"], 0)])
        score = answer_log_prob(module(ids).logits, ids, mask)
        with torch.no_grad():
            base = answer_log_prob(self.reference(ids).logits, ids, mask)
        good, bad = (score - base).chunk(2)
        return -F.logsigmoid(self.beta * (good - bad)).mean(), None

    def evaluate(self, max_batches: int = 20) -> dict:
        return {}
