"""Acceptance rules (6.3). Freeze the thresholds after a pilot, before the main comparison."""
from __future__ import annotations

import statistics


def check_gates(baseline: list, candidate: list, rules: dict, min_seeds: int = 3) -> dict:
    """baseline / candidate: one dict of metrics per seed.
    rules: {metric: (kind, amount)}, kind in
      "max_increase"  candidate - baseline <= amount           (e.g. BPB regression)
      "max_drop"      baseline - candidate <= amount           (e.g. recall)
      "min_reduction" (baseline - candidate)/baseline >= amount (e.g. latency, memory)
    """
    if not baseline or not candidate:
        raise ValueError("need results for both models")
    enough = len(baseline) >= min_seeds and len(candidate) >= min_seeds
    checks = {}
    for metric, (kind, amount) in rules.items():
        b = statistics.mean(r[metric] for r in baseline)
        c = statistics.mean(r[metric] for r in candidate)
        if kind == "max_increase":
            ok = c - b <= amount
        elif kind == "max_drop":
            ok = b - c <= amount
        elif kind == "min_reduction":
            ok = b != 0 and (b - c) / abs(b) >= amount
        else:
            raise ValueError(f"unknown rule {kind!r}")
        checks[metric] = {"baseline": b, "candidate": c, "rule": kind, "threshold": amount, "pass": ok}
    passed = all(v["pass"] for v in checks.values())
    return {"checks": checks, "seeds": (len(baseline), len(candidate)),
            "decision": ("go" if passed else "no-go") if enough else "inconclusive: too few seeds"}
