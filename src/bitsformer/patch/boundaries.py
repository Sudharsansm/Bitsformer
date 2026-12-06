"""Cutting the byte stream into patches (paper 3.2).

Using bytes 0..i only, at byte i we decide:
  start[i]  - a new patch begins at byte i
  finished  - which patches are now known to be complete, as (last_byte, known_at) pairs.
Entropy and fixed cuts are known as soon as the patch's last byte is read. A surprisal cut (Eq. 2)
is only known when the first byte of the NEXT patch is read, so there last_byte = known_at - 1.
The same function serves training and byte-by-byte writing, so both cut identically."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def decide_boundaries(ids, entropy, surprisal, config, patch_len: int = 0, closed_last: bool = True):
    """ids: list of bytes of ONE sequence; entropy[i]: uncertainty of the byte after i;
    surprisal[i]: -log q(ids[i] | earlier). Returns (start, finished, patch_len, closed_last);
    last_byte = -1 means the byte just before this call."""
    kind, tau = config.patcher_type, config.entropy_threshold
    lo, hi = config.min_patch_len, config.max_patch_len
    forced = set(config.force_boundary_bytes)
    start, finished = [], []
    for i, byte in enumerate(ids):
        new = closed_last
        if not new and kind == "surprisal":
            new = patch_len >= lo and surprisal[i] >= tau
            if new:
                finished.append((i - 1, i))
        patch_len = 1 if new else patch_len + 1
        if byte in forced:
            done = True
        elif kind == "fixed":
            done = patch_len >= config.fixed_patch_len
        elif kind == "entropy":
            done = patch_len >= hi or (patch_len >= lo and entropy[i] >= tau)
        else:                                         # surprisal: only the length limit is known early
            done = patch_len >= hi
        start.append(new)
        if done:
            finished.append((i, i))
        closed_last = done
    return start, finished, patch_len, closed_last


def entropy_and_surprisal(logits, ids, prev_logits=None):
    """logits: (T, V) patcher outputs; ids: (T,). Returns two Python lists."""
    logp = F.log_softmax(logits.float(), dim=-1)
    entropy = -(logp.exp() * logp).sum(-1)
    if prev_logits is None:
        first = logp.new_zeros(1)
    else:
        first = -F.log_softmax(prev_logits.float(), -1)[ids[0]].view(1)
    rest = -logp[:-1].gather(-1, ids[1:, None]).squeeze(-1)
    return entropy.tolist(), torch.cat([first, rest]).tolist()


def patch_strings(data: bytes, starts) -> list:
    cuts = [i for i, s in enumerate(starts) if s] + [len(data)]
    return [data[a:b] for a, b in zip(cuts[:-1], cuts[1:])]


@torch.no_grad()
def calibrate_threshold(model, sequences, target_patch_size: float = 4.0, iterations: int = 30):
    """Find tau so the average patch size is close to ``target_patch_size`` (RQ1 / A3).

    model: a BitsformerLM or BitsformerModel. sequences: list of lists of byte ids.
    Returns (tau, mean_patch_size)."""
    body = getattr(model, "model", model)
    cfg = body.config
    if cfg.patcher_type == "fixed":
        raise ValueError("fixed patches have no threshold")
    body.eval()
    device = next(body.parameters()).device
    cached = []
    for seq in sequences:
        ids = torch.tensor(seq, device=device)
        logits, _ = body.patcher(ids[None])
        cached.append((list(seq), *entropy_and_surprisal(logits[0], ids)))
    original = cfg.entropy_threshold

    def mean_size(tau):
        cfg.entropy_threshold = tau
        n = p = 0
        for ids, ent, sur in cached:
            starts = decide_boundaries(ids, ent, sur, cfg)[0]
            n, p = n + len(ids), p + sum(starts)
        return n / max(p, 1)

    low, high = 0.0, 40.0
    best = min(((abs(mean_size(t) - target_patch_size), t) for t in (low, high)))
    for _ in range(iterations):
        mid = (low + high) / 2
        size = mean_size(mid)
        best = min(best, (abs(size - target_patch_size), mid))
        if size < target_patch_size:
            low = mid
        else:
            high = mid
    tau = best[1]
    size = mean_size(tau)
    cfg.entropy_threshold = original
    return tau, size
