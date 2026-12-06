"""Streaming, beam search, repetition penalty, stop strings and many prompts."""
from __future__ import annotations

import codecs

import torch

from ..core.tokenization import BOS_ID, EOS_ID, PAD_ID, SEP_ID
from .generation import process_logits, sample


BANNED = (PAD_ID, BOS_ID, SEP_ID)


def _row(model, prompt):
    if isinstance(prompt, str):
        prompt = list(prompt.encode())
    if torch.is_tensor(prompt):
        prompt = prompt.flatten().tolist()
    if not prompt:
        raise ValueError("prompt must not be empty")
    return torch.tensor([prompt], device=model.device)


def penalize(logits, seen, penalty: float):
    """Make bytes already written less likely (penalty > 1)."""
    if penalty == 1.0 or not seen:
        return logits
    logits = logits.clone()
    index = torch.tensor(sorted(seen), device=logits.device)
    picked = logits[index]
    logits[index] = torch.where(picked > 0, picked / penalty, picked * penalty)
    return logits


def stream(model, prompt, max_new_bytes: int = 128, temperature: float = 0.0, top_k: int = 0,
           top_p: float = 1.0, repetition_penalty: float = 1.0, stop=(), generator=None, info: dict | None = None):
    """Yields text as it is written. Multi-byte characters are only yielded once complete;
    a stop string is never yielded.
    ``info``, if given, receives "new_bytes" and "finish_reason" ("stop" or "length")."""
    ids = _row(model, prompt)
    model.eval()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    stops = [stop] if isinstance(stop, str) else list(stop)
    held = max((len(s) for s in stops), default=1) - 1
    text, sent = "", 0
    with torch.no_grad():
        state = model.new_cache()
        out = model(ids, state=state)
    seen = set()
    info = {} if info is None else info
    info.update(new_bytes=0, finish_reason="length")
    for step in range(max_new_bytes):
        logits = penalize(out.logits[0, -1].float(), seen, repetition_penalty)
        token = sample(process_logits(logits, temperature, top_k, top_p, BANNED), generator)
        if token == EOS_ID:
            info["finish_reason"] = "stop"
            break
        info["new_bytes"] += 1
        seen.add(token)
        text += decoder.decode(bytes([token]))
        hits = [text.find(s) for s in stops if s in text]
        if hits:
            text = text[:min(hits)]
            info["finish_reason"] = "stop"
            break
        if len(text) - held > sent:
            yield text[sent:len(text) - held]
            sent = len(text) - held
        if step + 1 < max_new_bytes:
            with torch.no_grad():                  # not held across yield
                out = model(torch.tensor([[token]], device=model.device), state=state)
    else:
        text += decoder.decode(b"", final=True)
    if len(text) > sent:
        yield text[sent:]


@torch.no_grad()
def beam_search(model, prompt, num_beams: int = 4, max_new_bytes: int = 64, length_penalty: float = 1.0):
    """Returns [(ids including prompt, score)] best first. Score = log-probability / length**penalty."""
    if num_beams < 1:
        raise ValueError("num_beams must be >= 1")
    ids = _row(model, prompt)
    n = ids.shape[1]
    model.eval()
    state = model.new_cache()
    out = model(ids, state=state)
    beams = [([], 0.0, state, out.logits[0, -1])]
    done = []
    score = lambda new, total: total / max(len(new), 1) ** length_penalty
    for step in range(max_new_bytes):
        options = []
        for i, (new, total, _, logits) in enumerate(beams):
            logp = logits.float().clone()
            logp[list(BANNED)] = float("-inf")
            top = logp.log_softmax(-1).topk(num_beams + 1)
            options += [(total + float(v), i, int(t)) for v, t in zip(top.values, top.indices)]
        nxt = []
        for total, i, token in sorted(options, reverse=True):
            new = beams[i][0] + [token]
            if token == EOS_ID:
                done.append((new, score(new, total)))
                continue
            branch = beams[i][2].snapshot()
            logits = None
            if step + 1 < max_new_bytes:
                logits = model(torch.tensor([[token]], device=model.device), state=branch).logits[0, -1]
            nxt.append((new, total, branch, logits))
            if len(nxt) == num_beams:
                break
        beams = nxt
        if not beams or len(done) >= num_beams:
            break
    done += [(new, score(new, total)) for new, total, _, _ in beams]
    done.sort(key=lambda d: -d[1])
    prefix = ids[0, :n].tolist()
    return [(prefix + new, s) for new, s in done[:num_beams]]


def generate_many(model, prompts, **kwargs) -> list:
    """One after another (not a parallel batch)."""
    return ["".join([p] + list(stream(model, p, **kwargs))) for p in prompts]
