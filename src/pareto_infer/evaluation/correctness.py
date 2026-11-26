"""Top-1 agreement and a top-k KL against the baseline logits.

The KL is computed on the renormalized top-k logprobs the server returned.
The endpoint only exposes top-k scores. A token that falls outside one list
is assigned that list's cutoff to avoid treating small rank swaps as zero mass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


FLOOR = 1e-12


@dataclass
class QualityResult:
    top1: float
    kl: float
    prompts: int
    ok: bool
    reason: str = ""


def top1_agreement(baseline: list[list[str]], candidate: list[list[str]]) -> float:
    if len(baseline) != len(candidate) or not baseline:
        return 0.0
    hits = 0
    total = 0
    for left, right in zip(baseline, candidate):
        n = min(len(left), len(right))
        total += max(len(left), len(right))
        hits += sum(a == b for a, b in zip(left[:n], right[:n]))
    return hits / total if total else 0.0


def mean_kl(baseline: list[list[dict[str, float]]], candidate: list[list[dict[str, float]]]) -> float:
    """Mean KL(baseline || candidate) over positions, top-k renormalized."""
    if len(baseline) != len(candidate) or not baseline:
        return math.inf
    total = 0.0
    count = 0
    for left_prompt, right_prompt in zip(baseline, candidate):
        if len(left_prompt) != len(right_prompt) or not all(left_prompt) or not all(right_prompt):
            return math.inf
        n = len(left_prompt)
        for index in range(n):
            total += _kl(left_prompt[index], right_prompt[index])
            count += 1
    return total / count if count else math.inf


def judge(
    baseline_ids: list[list[str]],
    candidate_ids: list[list[str]],
    baseline_lp: list[list[dict[str, float]]],
    candidate_lp: list[list[dict[str, float]]],
    *,
    min_top1: float,
    max_kl: float,
) -> QualityResult:
    top1 = top1_agreement(baseline_ids, candidate_ids)
    kl = mean_kl(baseline_lp, candidate_lp) if baseline_lp and candidate_lp else 0.0
    if not candidate_lp and baseline_lp:
        return QualityResult(top1, math.inf, len(baseline_ids), False, "server returned no logprobs")
    ok = top1 >= min_top1 and kl <= max_kl
    reason = ""
    if top1 < min_top1:
        reason = f"top1 {top1:.4f} < {min_top1}"
    elif kl > max_kl:
        reason = f"kl {kl:.4f} > {max_kl}"
    return QualityResult(top1, kl, len(baseline_ids), ok, reason)


def _kl(left: dict[str, float], right: dict[str, float]) -> float:
    keys = set(left) | set(right)
    left_cutoff = min(left.values(), default=math.log(FLOOR))
    right_cutoff = min(right.values(), default=math.log(FLOOR))
    p = _renorm({key: left.get(key, left_cutoff) for key in keys})
    q = _renorm({key: right.get(key, right_cutoff) for key in keys})
    total = 0.0
    for key, p_log in p.items():
        p_prob = math.exp(p_log)
        total += p_prob * (p_log - q[key])
    return max(total, 0.0)


def _renorm(logprobs: dict[str, float]) -> dict[str, float]:
    if not logprobs:
        return {}
    peak = max(logprobs.values())
    weights = {key: math.exp(value - peak) for key, value in logprobs.items()}
    scale = sum(weights.values())
    return {key: math.log(weight / scale) for key, weight in weights.items()}
