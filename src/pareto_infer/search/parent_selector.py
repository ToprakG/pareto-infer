"""Which frontier point the next edit starts from. This module does not write."""

from __future__ import annotations

from pareto_infer.storage.database import CandidateRow, ExperimentRow

FAILURES = {"failed", "failed_slo", "failed_quality", "discarded", "crash", "foul"}


def failure_streak(experiments: list[ExperimentRow], parent_id: str, stage: str) -> int:
    kids = [exp for exp in experiments if exp.parent_id == parent_id]
    kids.sort(key=lambda exp: exp.created_at, reverse=True)
    streak = 0
    for exp in kids:
        if exp.stage == stage and (exp.status or "") in FAILURES:
            streak += 1
        elif exp.status:
            break
    return streak


def select_parent(
    candidates: list[CandidateRow],
    experiments: list[ExperimentRow],
    stage: str,
) -> CandidateRow:
    if not candidates:
        raise LookupError("no candidates exist yet. Run init.")
    baseline = next((cand for cand in candidates if cand.id == "candidate-0000"), candidates[0])

    def eligible(cand: CandidateRow) -> bool:
        return failure_streak(experiments, cand.id, stage) < 3

    frontier = [cand for cand in candidates if cand.status == "frontier" and eligible(cand)]
    if frontier:
        return _least_explored(frontier, experiments)
    near = [cand for cand in candidates if cand.status == "near_miss" and eligible(cand)
            and cand.manifest.get("search_metrics")]
    if near:
        return min(near, key=near_miss_rank)
    uncertain = [cand for cand in candidates if cand.status == "uncertain" and eligible(cand)]
    if uncertain:
        return max(uncertain, key=lambda cand: cand.uncertainty)
    return baseline


def near_miss_rank(candidate: CandidateRow) -> tuple[float, float, str]:
    axes = candidate.manifest["search_metrics"]
    return (
        sum(value for value in axes if value > 0),
        sum(value for value in axes if value < 0),
        candidate.id,
    )


def _least_explored(frontier: list[CandidateRow], experiments: list[ExperimentRow]) -> CandidateRow:
    width = max(len(cand.vector) for cand in frontier)
    ranges: list[float] = []
    for index in range(width):
        values = [cand.vector[index] for cand in frontier if len(cand.vector) > index]
        if not values:
            ranges.append(0.0)
            continue
        base = max(abs(value) for value in values) or 1.0
        ranges.append((max(values) - min(values)) / base)
    focus = ranges.index(min(ranges)) if ranges else 0

    def children(cand: CandidateRow) -> int:
        return sum(1 for exp in experiments if exp.parent_id == cand.id)

    def score(cand: CandidateRow) -> tuple[int, float]:
        value = cand.vector[focus] if len(cand.vector) > focus else 0.0
        return (children(cand), -value)

    return min(frontier, key=score)
