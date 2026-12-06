"""Tiered attention over exact, summarised and retrieved entries."""
from __future__ import annotations

import torch

from ..attention.functional import repeat_kv, sdpa


class TieredMemoryMixin:
    """Hierarchical context memory (3.6) of a global layer: exact recent window, summaries, top-k."""

    # tiered memory ------------------------------------------------------
    def _chunks_before(self, unit):
        """Number of chunks that are fully older than the exact recent window of ``unit``."""
        return (unit - self.recent + 1).clamp_min(0) // self.chunk

    def _tiered(self, q, k, v, start, cache):
        """Query at unit u sees: exact entries not yet compressed, one summary per older chunk (tier 2),
        and the exact entries of the top-k older chunks (tier 3). Same rule in training and decoding."""
        B, _, T, hd = q.shape
        device, size = q.device, self.chunk * self.m
        if cache is not None:
            base_chunk = cache.chunks_done
            if len(cache.k):
                k_raw = torch.cat([cache.k.get(), k], 2)
                v_raw = torch.cat([cache.v.get(), v], 2)
            else:
                k_raw, v_raw = k, v
        else:
            base_chunk, k_raw, v_raw = 0, k, v
        base = base_chunk * size                       # global index of k_raw[:, :, 0]
        end = start + T
        qidx = torch.arange(start, end, device=device)
        ncomp = self._chunks_before(qidx // self.m)    # per query
        total = int(ncomp[-1])                         # chunks compressed for the newest query

        sum_k = None if cache is None else cache.sum_k
        sum_v = None if cache is None else cache.sum_v
        if total > base_chunk:                         # summarise newly finished chunks
            n_new = total - base_chunk
            shape = (B, self.kv_heads, n_new, size, hd)
            nk, nv = self.compressor(k_raw[:, :, :n_new * size].reshape(shape),
                                     v_raw[:, :, :n_new * size].reshape(shape))
            sum_k = nk if sum_k is None else torch.cat([sum_k, nk], 2)
            sum_v = nv if sum_v is None else torch.cat([sum_v, nv], 2)

        reps = self.heads // self.kv_heads
        kpos = torch.arange(base, end, device=device)
        kchunk = kpos // size
        raw_ok = (kpos[None, :] <= qidx[:, None]) & (kchunk[None, :] >= ncomp[:, None])
        raw_ok = raw_ok[None].expand(B, -1, -1)
        slow = [] if cache is None else cache.slow
        slow_k, slow_v, slow_ids = None, None, []
        picked = None
        if self.top_k > 0 and total > 0:
            scores = torch.einsum("bhtd,bhsd->bts", q.float(), repeat_kv(sum_k, reps).float())
            allowed = torch.arange(total, device=device)[None, None, :] < ncomp[None, :, None]
            scores = scores.masked_fill(~allowed, float("-inf"))
            top = scores.topk(min(self.top_k, total), dim=-1)
            picked = torch.zeros(B, T, total, dtype=torch.bool, device=device)
            picked.scatter_(2, top.indices, torch.isfinite(top.values))
            if base_chunk and slow:                    # fetch only the chunks some query selected
                slow_ids = picked[..., :base_chunk].any(0).any(0).nonzero().flatten().tolist()
                if slow_ids:
                    slow_k = torch.cat([slow[i][0].to(device) for i in slow_ids], 2)
                    slow_v = torch.cat([slow[i][1].to(device) for i in slow_ids], 2)
            inside = kchunk < total
            if inside.any():
                raw_ok = raw_ok.clone()
                cols = inside.nonzero().flatten()
                raw_ok[:, :, cols] = raw_ok[:, :, cols] | picked[:, :, kchunk[cols]]
                raw_ok = raw_ok & (kpos[None, None, :] <= qidx[None, :, None])

        keys, values, masks = [k_raw], [v_raw], [raw_ok]
        if sum_k is not None:
            n_sum = sum_k.shape[2]
            ok = torch.arange(n_sum, device=device)[None, :] < ncomp[:, None]
            keys.append(sum_k)
            values.append(sum_v)
            masks.append(ok[None].expand(B, -1, -1))
        if slow_k is not None:
            ids = torch.tensor(slow_ids, device=device).repeat_interleave(size)
            keys.append(slow_k)
            values.append(slow_v)
            masks.append(picked[:, :, ids])
        keys_all = repeat_kv(torch.cat(keys, 2), reps)
        values_all = repeat_kv(torch.cat(values, 2), reps)
        mask = torch.cat(masks, 2)[:, None]
        y = sdpa(q, keys_all, values_all, mask=mask, dropout=self.dropout if self.training else 0.0)

        if self.measure_retrieval and cache is None:   # retrieval-consistency loss (5.3)
            with torch.no_grad():
                full = sdpa(q, repeat_kv(k_raw, reps), repeat_kv(v_raw, reps), causal=True)
            self.retrieval_loss = (y.float() - full.float()).pow(2).mean()

        if cache is not None:
            moved = total - base_chunk
            if moved > 0:
                if self.top_k > 0:
                    for i in range(moved):
                        part = slice(i * size, (i + 1) * size)
                        cache.slow.append((k_raw[:, :, part].clone(), v_raw[:, :, part].clone()))
                k_raw, v_raw = k_raw[:, :, moved * size:], v_raw[:, :, moved * size:]
            cache.k.data, cache.v.data = k_raw, v_raw
            cache.k.dtype, cache.v.dtype = k_raw.dtype, v_raw.dtype
            cache.sum_k, cache.sum_v = sum_k, sum_v
            cache.chunks_done = total
            cache.seen += T
        return y
