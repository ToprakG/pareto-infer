"""Conservative intervals. Membership uses the cautious side, never the best trial."""

from __future__ import annotations

import math
import statistics

Z90 = 1.64485


def percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("percentile of an empty sample")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def conservative(trials: list[float], direction: str, z: float = Z90) -> tuple[float, float, float]:
    """Return (point estimate, lower 90%, upper 90%).

    A single trial has no interval. The bounds then equal the point estimate,
    and the caller must not treat that as a confirmed keep.
    """
    if not trials:
        raise ValueError("no trials")
    mean = statistics.fmean(trials)
    if len(trials) < 2:
        return mean, mean, mean
    spread = statistics.stdev(trials) / math.sqrt(len(trials))
    return mean, mean - z * spread, mean + z * spread


def cautious(trials: list[float], direction: str) -> float:
    _mean, low, high = conservative(trials, direction)
    if len(trials) < 2:
        return _mean
    return low if direction == "max" else high
