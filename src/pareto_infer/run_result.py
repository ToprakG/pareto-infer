"""Summarize the confirmed evidence when the supervisor reaches its run limit."""

from __future__ import annotations

import json
from pathlib import Path

from pareto_infer.search.parent_selector import near_miss_rank
from pareto_infer.spec import Goal
from pareto_infer.storage.database import CandidateRow, Database


def write_run_result(
    db: Database, goal: Goal, path: Path, stop_reason: str, completed: int, *, target_speedup: float | None = None
) -> str:
    candidates = db.candidates()
    frontier = [candidate for candidate in candidates if candidate.status == "frontier" and candidate.feasible]
    near = [
        candidate for candidate in candidates
        if candidate.status == "near_miss" and candidate.manifest.get("search_metrics")
    ]
    baseline = next((candidate for candidate in candidates if candidate.id == "candidate-0000" and candidate.vector), None)
    feasible_improvement = any(candidate.id != "candidate-0000" for candidate in frontier)
    best: CandidateRow | None = None
    if frontier:
        outcome = "goal_met"
        detail = f"Goal met. Confirmed frontier: {', '.join(candidate.id for candidate in frontier)}."
        if len(frontier) == 1:
            best = frontier[0]
        if not feasible_improvement:
            detail = "Goal met by the baseline. No improvement was confirmed."
    else:
        best = min(near, key=near_miss_rank) if near else baseline
        outcome = "goal_not_met" if best is not None else "no_confirmed_result"
        detail = (
            f"Goal not met. Best confirmed configuration: {best.id} ({best.status})."
            if best is not None else "No confirmed configuration was measured."
        )
        if best is not None:
            validation = best.manifest.get("validation", {})
            misses = validation.get("slack") or []
            if misses:
                detail += " Remaining misses: " + ", ".join(misses) + "."

    def describe(candidate: CandidateRow) -> dict:
        validation = candidate.manifest.get("validation", {})
        return {
            "candidate_id": candidate.id,
            "git_ref": candidate.git_ref,
            "commit": candidate.commit_sha,
            "status": candidate.status,
            "feasible": candidate.feasible,
            "configuration": candidate.manifest.get("configuration", {}),
            "objectives": dict(zip(goal.objective_names(), candidate.vector)),
            "remaining_misses": validation.get("slack", []),
        }

    result = {
        "outcome": outcome,
        "stop_reason": stop_reason,
        "experiments_completed": completed,
        "best_confirmed": describe(best) if best is not None else None,
        "frontier": [describe(candidate) for candidate in frontier],
        "feasible_improvement_confirmed": feasible_improvement,
        "search_progress_confirmed": bool(near),
    }
    if target_speedup is not None:
        baseline_value = baseline.vector[0] if baseline is not None and baseline.vector else 0
        scores = [candidate.vector[0] for candidate in frontier if candidate.vector]
        achieved_speedup = max(scores) / baseline_value if scores and baseline_value > 0 else None
        target_met = achieved_speedup is not None and achieved_speedup >= target_speedup
        if not target_met and best is not None:
            result["outcome"] = "goal_not_met"
        result["performance_target"] = {
            "target_speedup": target_speedup,
            "best_confirmed_speedup": achieved_speedup,
            "met": target_met,
        }
        if achieved_speedup is not None:
            verb = "met" if target_met else "missed"
            detail = (
                f"Performance target {verb}. Best confirmed was {achieved_speedup:.2f}× baseline "
                f"against {target_speedup:g}×."
            )
        else:
            detail += f" No confirmed rate was available for the {target_speedup:g}× target."
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path)
    return f"{stop_reason.capitalize()}. {detail}"
