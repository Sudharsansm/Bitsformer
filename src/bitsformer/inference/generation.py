"""Writing bytes: sampling, greedy decoding and speculative decoding (3.5, 3.8)."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..core.tokenization import BOS_ID, EOS_ID, PAD_ID, SEP_ID


def process_logits(logits, temperature=1.0, top_k=0, top_p=1.0, banned=(PAD_ID, BOS_ID, SEP_ID)):
    """logits: (V,) -> probabilities."""
    logits = logits.float().clone()
    for i in banned:
        if i < logits.shape[-1]:
            logits[i] = float("-inf")
    if temperature <= 0:
        probs = torch.zeros_like(logits)
        probs[logits.argmax()] = 1.0
        return probs
    logits = logits / temperature
    if top_k and top_k < logits.shape[-1]:
        logits[logits < logits.topk(top_k).values[-1]] = float("-inf")
    probs = logits.softmax(-1)
    if top_p < 1.0:
        sorted_p, order = probs.sort(descending=True)
        drop = sorted_p.cumsum(-1) - sorted_p >= top_p
        probs[order[drop]] = 0.0
        probs = probs / probs.sum()
    return probs


def sample(probs, generator=None) -> int:
    return int(torch.multinomial(probs, 1, generator=generator))


def _as_row(input_ids):
    if input_ids.dim() == 1:
        input_ids = input_ids[None]
    if input_ids.shape[0] != 1:
        raise ValueError("generate handles one sequence at a time; loop over your batch")
    return input_ids


@torch.no_grad()
def generate_ids(model, input_ids, max_new_bytes: int = 64, temperature: float = 0.0, top_k: int = 0,
                 top_p: float = 1.0, eos_token_id: int | None = EOS_ID, generator=None,
                 kv_cache_bits: int | None = None, banned=(PAD_ID, BOS_ID, SEP_ID)):
    """Returns prompt + new ids, shape (1, n)."""
    input_ids = _as_row(input_ids).to(model.device)
    was_training = model.training
    model.eval()
    state = model.new_cache(kv_cache_bits)
    out = model(input_ids, state=state)
    ids = input_ids
    for step in range(max_new_bytes):
        token = sample(process_logits(out.logits[0, -1], temperature, top_k, top_p, banned), generator)
        nxt = ids.new_tensor([[token]])
        ids = torch.cat([ids, nxt], 1)
        if token == eos_token_id or step == max_new_bytes - 1:
            break
        out = model(nxt, state=state)
    model.train(was_training)
    return ids


@torch.no_grad()
def generate_conditional(model, input_ids, attention_mask=None, **kwargs):
    """Source ids in, target ids out (without the BOS start)."""
    input_ids = _as_row(input_ids).to(model.device)
    model.eval()
    return decode_from_source(model, model.encode(input_ids, attention_mask), **kwargs)


@torch.no_grad()
def decode_from_source(model, source, prompt_ids=None, max_new_bytes: int = 64, temperature: float = 0.0,
                       top_k: int = 0, top_p: float = 1.0, eos_token_id: int = EOS_ID, generator=None):
    """Write from an encoded source. prompt_ids: optional list of bytes already in the target."""
    model.eval()
    device = model.device
    state = model.new_cache()
    nxt = torch.tensor([[BOS_ID] + list(prompt_ids or [])], device=device)
    produced = []
    for _ in range(max_new_bytes):
        out = model(decoder_input_ids=nxt, encoder_outputs=source, state=state)
        token = sample(process_logits(out.logits[0, -1], temperature, top_k, top_p), generator)
        if token == eos_token_id:
            break
        produced.append(token)
        nxt = torch.tensor([[token]], device=device)
    return torch.tensor([produced], dtype=torch.long, device=device)


@dataclass
class SpeculativeStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    target_calls: int = 0
    new_bytes: int = 0

    @property
    def acceptance_rate(self):
        return self.accepted / max(self.drafted, 1)


@torch.no_grad()
def speculative_generate(model, input_ids, draft_model=None, max_new_bytes: int = 64, num_draft: int = 4,
                         temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
                         eos_token_id: int | None = EOS_ID, generator=None):
    """Speculative decoding (Leviathan et al.). The output follows the target model's distribution.

    draft_model: a smaller model, the target's patcher (``model.model.patcher``), or None to use the
    target's multi-byte heads. Returns (ids, SpeculativeStats)."""
    from ..patch.patcher import Patcher

    ids = _as_row(input_ids).to(model.device)
    prompt_len = ids.shape[1]
    model.eval()
    use_heads = draft_model is None
    if use_heads and not len(getattr(model, "multi_heads", [])):
        raise ValueError("no draft_model given and the model has no multi-byte heads")
    if draft_model is not None:
        draft_model.eval()
    stats = SpeculativeStats()
    probs_of = lambda logits: process_logits(logits, temperature, top_k, top_p)

    state = model.new_cache()
    out = model(ids[:, :-1], state=state) if ids.shape[1] > 1 else None
    pending = ids[:, -1:]                       # accepted, not yet fed to the target
    is_patcher = isinstance(draft_model, Patcher)

    def draft_start(history):
        if is_patcher:
            caches = [dict() for _ in draft_model.blocks]
            logits, caches = draft_model(history, caches, 0)
            return logits[0, -1], caches
        s = draft_model.new_cache()
        return draft_model(history, state=s).logits[0, -1], s

    while ids.shape[1] - prompt_len < max_new_bytes:
        k = max(0, min(num_draft, max_new_bytes - (ids.shape[1] - prompt_len) - 1))
        out = model(pending, state=state)
        stats.target_calls += 1
        last_logits = out.logits[0, -1]
        draft, draft_probs = [], []
        if k:
            if use_heads:
                heads = model.draft_heads(out.last_hidden_state[0, -1])
                firsts = [last_logits] + heads
                for logits in firsts[:k]:
                    p = probs_of(logits)
                    draft.append(sample(p, generator))
                    draft_probs.append(p)
            else:
                history = ids if not is_patcher else ids[:, -4 * draft_model.config.window:]
                d_logits, d_state = draft_start(history)
                for i in range(k):
                    p = probs_of(d_logits)
                    token = sample(p, generator)
                    draft.append(token)
                    draft_probs.append(p)
                    if i + 1 == k:
                        break
                    step = ids.new_tensor([[token]])
                    if is_patcher:
                        pos = history.shape[1] + i
                        logits, d_state = draft_model(step, d_state, pos)
                        d_logits = logits[0, -1]
                    else:
                        d_logits = draft_model(step, state=d_state).logits[0, -1]

        # verify the whole draft with one target call
        mid = state.snapshot()
        target_logits = [last_logits]
        if draft:
            verify = model(ids.new_tensor([draft]), state=state)
            stats.target_calls += 1
            target_logits += list(verify.logits[0])
        accepted, replaced = [], None
        for i, token in enumerate(draft):
            p, q = probs_of(target_logits[i]), draft_probs[i]
            ratio = float(p[token] / q[token].clamp_min(1e-30))
            if float(torch.rand((), generator=generator)) <= min(1.0, ratio):
                accepted.append(token)
            else:
                residual = (p - q).clamp_min(0)
                residual = residual / residual.sum() if float(residual.sum()) > 0 else p
                replaced = sample(residual, generator)
                break
        if replaced is None:                    # all accepted (or nothing drafted): one bonus byte
            bonus = sample(probs_of(target_logits[len(draft)]), generator)
            new = accepted + [bonus]
        else:
            new = accepted + [replaced]
        stats.rounds += 1
        stats.drafted += len(draft)
        stats.accepted += len(accepted)

        if eos_token_id in new:
            new = new[:new.index(eos_token_id) + 1]
        new = new[:max_new_bytes - (ids.shape[1] - prompt_len)]
        ids = torch.cat([ids, ids.new_tensor([new])], 1)
        stats.new_bytes += len(new)
        if new and new[-1] == eos_token_id:
            break
        # keep the target state exactly up to the last accepted draft byte
        if replaced is None:
            pending = ids.new_tensor([[new[-1]]])
        else:
            state = mid
            if accepted:
                model(ids.new_tensor([accepted]), state=state)
                stats.target_calls += 1
            pending = ids.new_tensor([[replaced]])
    return ids, stats
