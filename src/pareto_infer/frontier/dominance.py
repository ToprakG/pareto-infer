"""Feasibility, dominance, and hypervolume. Pure functions. No I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import fmean

from pareto_infer.evaluation.correctness import QualityResult
from pareto_infer.evaluation.statistics import cautious
from pareto_infer.spec import Constraints, Goal


@dataclass
class Decision:
    status: str  # kept, discarded, uncertain, failed_slo, failed_quality, crash
    reason: str
    drop_ids: list[str]
    slack: list[str]
    vector: list[float] = field(default_factory=list)
    uncertainty: float = 0.0
    search_metrics: list[float] = field(default_factory=list)


def constraint_slack(stats: dict[str, float], constraints: Constraints) -> list[str]:
    misses: list[str] = []
    if constraints.ttft_p99_ms is not None and stats.get("ttft_p99_ms", 0.0) > constraints.ttft_p99_ms:
        over = stats["ttft_p99_ms"] - constraints.ttft_p99_ms
        misses.append(f"ttft_p99 over by {over:.1f} ms")
    if constraints.itl_p99_ms is not None and stats.get("itl_p99_ms", 0.0) > constraints.itl_p99_ms:
        over = stats["itl_p99_ms"] - constraints.itl_p99_ms
        misses.append(f"itl_p99 over by {over:.1f} ms")
    if constraints.max_vram_gb is not None and stats.get("vram_gb", 0.0) > constraints.max_vram_gb:
        over = stats["vram_gb"] - constraints.max_vram_gb
        misses.append(f"vram over by {over:.2f} GB")
    return misses


def vector_from(per_concurrency: dict[int, dict[str, float]], goal: Goal) -> list[float]:
    values: list[float] = []
    for obj in goal.objectives:
        for conc in obj.concurrencies:
            values.append(float(per_concurrency[conc][obj.metric]))
    return values


def dominates(
    left: list[float],
    right: list[float],
    directions: list[str],
    *,
    noise_fraction: float,
    scales: list[float],
) -> bool:
    """True when left is at least as good as right on every axis and better beyond noise on one."""
    better = False
    for lv, rv, direction, scale in zip(left, right, directions, scales):
        margin = max(abs(scale) * noise_fraction, 1e-9)
        if direction == "max":
            if lv < rv - margin:
                return False
            if lv > rv + margin:
                better = True
        else:
            if lv > rv + margin:
                return False
            if lv < rv - margin:
                better = True
    return better


def within_noise(
    left: list[float],
    right: list[float],
    directions: list[str],
    *,
    noise_fraction: float,
    scales: list[float],
) -> bool:
    for lv, rv, _direction, scale in zip(left, right, directions, scales):
        margin = max(abs(scale) * noise_fraction, 1e-9)
        if abs(lv - rv) > margin:
            return False
    return True


def hypervolume(points: list[list[float]], reference: list[float]) -> float:
    """Dominated hypervolume for maximization against `reference`.

    Minimize objectives must be negated by the caller before they arrive here.
    """
    if not points:
        return 0.0
    dim = len(reference)
    keep = [point for point in points if len(point) == dim and all(point[i] > reference[i] for i in range(dim))]
    return _hv(keep, reference)


def _hv(points: list[list[float]], reference: list[float]) -> float:
    if not points:
        return 0.0
    if len(reference) == 1:
        return max(point[0] for point in points) - reference[0]
    heights = sorted({point[-1] for point in points}, reverse=True)
    bounds = heights + [reference[-1]]
    volume = 0.0
    for index in range(len(bounds) - 1):
        height = bounds[index] - bounds[index + 1]
        if height <= 0:
            continue
        active = [point[:-1] for point in points if point[-1] >= bounds[index] - 1e-12]
        volume += height * _hv(active, reference[:-1])
    return volume


def to_maximization(vector: list[float], directions: list[str]) -> list[float]:
    return [value if direction == "max" else -value for value, direction in zip(vector, directions)]


def nadir_from_baseline(baseline: list[float], directions: list[str]) -> list[float]:
    """Reference point worse than the baseline, in maximization space."""
    nadir: list[float] = []
    for value, direction in zip(baseline, directions):
        if direction == "max":
            nadir.append(value * 0.5 if value > 0 else value - 1.0)
        else:
            # Minimized metric, stored negated in maximization space.
            nadir.append((-2.0 * value) if value > 0 else value - 1.0)
    return nadir


def search_metrics(trials: list[dict[int, dict[str, float]]], goal: Goal) -> list[float]:
    """Lower is better. Track each latency violation and raw throughput at each load."""
    axes = []
    for conc in goal.concurrencies:
        for metric in ("ttft_p99_ms", "itl_p99_ms"):
            limit = getattr(goal.constraints, metric)
            if limit is not None and limit > 0:
                upper = cautious([trial[conc][metric] for trial in trials], "min")
                axes.append(max(0.0, upper / limit - 1.0))
    axes.extend(
        -max(0.0, cautious([trial[conc]["output_tok_s"] for trial in trials], "max"))
        for conc in goal.concurrencies
    )
    return axes


def advances_search(point: list[float], reference: list[float], goal: Goal) -> bool:
    latency_axes = len(point) - len(goal.concurrencies)
    if not reference or len(reference) != len(point) or not any(reference[:latency_axes]):
        return False
    scales = [max(1.0, abs(value)) for value in reference]
    if any(value > prior + 0.015 * scale for value, prior, scale in zip(point, reference, scales)):
        return False
    return any(
        point[i] < reference[i] - 0.015 * scales[i]
        for i in range(latency_axes)
    )


def judge_confirmation(
    *,
    trials: list[dict[int, dict[str, float]]],
    goal: Goal,
    frontier: list[tuple[str, list[float]]],
    scales: list[float],
    quality_ok: bool,
    quality_reason: str,
    quality_samples: list[QualityResult | None] | None = None,
    noise_fraction: float = 0.015,
) -> Decision:
    if not quality_ok:
        return Decision("failed_quality", quality_reason or "quality gate failed", [], [])
    if len(trials) < 2:
        return Decision("uncertain", "fewer than two confirmation trials", [], [])
    directions = goal.directions()
    cautious_per: dict[int, dict[str, float]] = {}
    slack: list[str] = []
    # Aggregate constraint metrics across concurrencies by taking the worst cautious bound.
    worst: dict[str, float] = {}
    for conc in goal.concurrencies:
        cautious_per[conc] = {}
        for metric, direction in _metric_directions(goal):
            samples = [trial[conc][metric] for trial in trials]
            bound = cautious(samples, direction)
            cautious_per[conc][metric] = bound
            if metric in {"ttft_p99_ms", "itl_p99_ms", "vram_gb"}:
                previous = worst.get(metric)
                if previous is None or (direction == "min" and bound > previous) or (
                    direction == "max" and bound < previous
                ):
                    worst[metric] = bound
    # Constraint directions are always "lower is safer" for the caps we store.
    for metric in ("ttft_p99_ms", "itl_p99_ms", "vram_gb"):
        if metric not in worst:
            # Still check each concurrency's cautious value when the metric was measured.
            values = [trial_stats[metric] for trial_stats in cautious_per.values() if metric in trial_stats]
            if values:
                worst[metric] = max(values)
    vector = vector_from(cautious_per, goal)
    optimistic = [
        cautious([trial[conc][obj.metric] for trial in trials], "min" if obj.direction == "max" else "max")
        for obj in goal.objectives for conc in obj.concurrencies
    ]
    uncertainty = max((abs(high - low) for low, high in zip(vector, optimistic)), default=0.0)
    if quality_samples and all(sample is not None for sample in quality_samples):
        top1 = cautious([sample.top1 for sample in quality_samples if sample is not None], "max")
        kl = cautious([sample.kl for sample in quality_samples if sample is not None], "min")
        if top1 < goal.constraints.min_top1_match or kl > goal.constraints.max_kl_div:
            return Decision(
                "uncertain", "conservative quality bound crosses a constraint", [], [], vector, uncertainty
            )
    slack = constraint_slack(worst, goal.constraints)
    progress = search_metrics(trials, goal)
    if slack:
        # Distinguish a hard miss from an interval that merely crosses the cap.
        point_slack = _point_slack(trials, goal)
        if point_slack:
            return Decision("failed_slo", "; ".join(point_slack), [], point_slack, vector, search_metrics=progress)
        return Decision("uncertain", "conservative bound crosses a constraint: " + "; ".join(slack), [], slack, vector, uncertainty, progress)
    for cid, other in frontier:
        optimistic_dominated = dominates(other, optimistic, directions, noise_fraction=noise_fraction, scales=scales)
        if optimistic_dominated:
            return Decision("discarded", f"dominated by {cid}", [], [])
        lower_identical = within_noise(vector, other, directions, noise_fraction=noise_fraction, scales=scales)
        upper_identical = within_noise(optimistic, other, directions, noise_fraction=noise_fraction, scales=scales)
        if lower_identical and upper_identical:
            return Decision("discarded", f"inside the noise box of {cid}", [], [])
        if lower_identical or dominates(other, vector, directions, noise_fraction=noise_fraction, scales=scales):
            return Decision("uncertain", f"objective interval crosses {cid}", [], [], vector, uncertainty)
    drop = [
        cid
        for cid, other in frontier
        if dominates(vector, other, directions, noise_fraction=noise_fraction, scales=scales)
    ]
    return Decision("kept", "feasible and non-dominated", drop, [], vector, search_metrics=progress)


def screen_is_promising(
    per_concurrency: dict[int, dict[str, float]],
    goal: Goal,
    frontier: list[tuple[str, list[float]]],
    scales: list[float],
    *,
    noise_fraction: float = 0.015,
) -> tuple[bool, str]:
    merged = {
        "ttft_p99_ms": max(stats.get("ttft_p99_ms", 0.0) for stats in per_concurrency.values()),
        "itl_p99_ms": max(stats.get("itl_p99_ms", 0.0) for stats in per_concurrency.values()),
        "vram_gb": max(stats.get("vram_gb", 0.0) for stats in per_concurrency.values()),
    }
    slack = constraint_slack(merged, goal.constraints)
    if slack:
        return False, "; ".join(slack)
    vector = vector_from(per_concurrency, goal)
    directions = goal.directions()
    for cid, other in frontier:
        if dominates(other, vector, directions, noise_fraction=noise_fraction, scales=scales):
            return False, f"screen dominated by {cid}"
    return True, ""


def _metric_directions(goal: Goal) -> list[tuple[str, str]]:
    pairs = [(obj.metric, obj.direction) for obj in goal.objectives]
    for metric in ("ttft_p99_ms", "itl_p99_ms", "vram_gb", "output_tok_s", "goodput_tok_s"):
        if metric not in {pair[0] for pair in pairs}:
            direction = "min" if metric in {"ttft_p99_ms", "itl_p99_ms", "vram_gb"} else "max"
            pairs.append((metric, direction))
    return pairs


def _point_slack(trials: list[dict[int, dict[str, float]]], goal: Goal) -> list[str]:
    means: dict[str, float] = {}
    for metric in ("ttft_p99_ms", "itl_p99_ms", "vram_gb"):
        samples = [trial[conc][metric] for trial in trials for conc in goal.concurrencies if metric in trial[conc]]
        if samples:
            means[metric] = max(fmean(trial[conc][metric] for trial in trials) for conc in goal.concurrencies)
    return constraint_slack(means, goal.constraints)
