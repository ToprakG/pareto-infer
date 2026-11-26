"""Which optimization family is open. The agent does not grant itself a later stage."""

from __future__ import annotations

from pareto_infer.spec import SearchSpace
from pareto_infer.storage.database import ExperimentRow


def open_stages(
    search: SearchSpace,
    *,
    feasible_exists: bool,
    frontier_size: int,
    uncertain_exists: bool,
    same_constraint_misses: int,
    has_profile: bool,
) -> set[str]:
    stages: set[str] = set()
    if search.tune_cli_flags:
        stages.add("runtime")
    if search.tune_cli_flags and (feasible_exists or same_constraint_misses >= 3):
        stages.add("local")
    if has_profile and (search.tune_kernel_configs or search.write_custom_kernels):
        stages.add("kernels")
    if frontier_size >= 2 or uncertain_exists:
        stages.add("refinement")
    return stages


def choose_stage(stages: set[str], recent: list[ExperimentRow]) -> str:
    if not stages:
        return "runtime"
    if "refinement" in stages and any(exp.status == "uncertain" for exp in recent):
        return "refinement"
    recent_runtime_failures = sum(
        1 for exp in recent[:3] if exp.stage in {"runtime", "local"} and exp.status in {"failed_slo", "discarded", "failed"}
    )
    if "kernels" in stages and recent_runtime_failures >= 2:
        return "kernels"
    if "local" in stages and recent_runtime_failures >= 1:
        return "local"
    if "runtime" in stages:
        return "runtime"
    return sorted(stages)[0]


def binding_constraint(recent: list[ExperimentRow]) -> tuple[str, int]:
    counts: dict[str, int] = {}
    for exp in recent:
        if exp.status not in {"failed_slo", "near_miss"}:
            continue
        for piece in (exp.slack or "").split(";"):
            name = piece.strip().split(" ", 1)[0]
            if name:
                counts[name] = counts.get(name, 0) + 1
    if not counts:
        return "", 0
    name = max(counts, key=counts.get)
    return name, counts[name]
