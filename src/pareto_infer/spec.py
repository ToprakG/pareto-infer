"""The user's goal. Loaded from pareto.yaml. The agent cannot write this file."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Objective:
    metric: str
    concurrencies: list[int]
    direction: str  # max | min

    def key(self, concurrency: int) -> str:
        return f"{self.metric}_c{concurrency}"


@dataclass
class Constraints:
    ttft_p99_ms: float | None = None
    itl_p99_ms: float | None = None
    max_vram_gb: float | None = None
    min_top1_match: float = 0.985
    max_kl_div: float = 0.008

    def latency_caps_set(self) -> bool:
        return self.ttft_p99_ms is not None or self.itl_p99_ms is not None


@dataclass
class SearchSpace:
    tune_cli_flags: bool = True
    tune_kernel_configs: bool = True
    write_custom_kernels: bool = True
    allow_quantization: bool = False
    allow_speculative: bool = False


@dataclass
class Goal:
    model_id: str
    dtype: str
    pin_to_shm: bool
    tensor_parallel: int
    engine_selection: str
    engine_include: list[str]
    baseline_engine: str | None
    allowed_engines: list[str]
    port: int
    gpus: list[int]
    workload: str
    concurrencies: list[int]
    constraints: Constraints
    objectives: list[Objective]
    search: SearchSpace
    agent_command: str | None
    step_timeout_sec: int
    max_hours: float
    prompt_tokens: int = 512
    new_tokens: int = 256
    quality_prompts: int = 32

    def __post_init__(self) -> None:
        _reject_overlap(self.constraints, self.objectives)

    def objective_names(self) -> list[str]:
        names: list[str] = []
        for obj in self.objectives:
            for conc in obj.concurrencies:
                names.append(obj.key(conc))
        return names

    def directions(self) -> list[str]:
        dirs: list[str] = []
        for obj in self.objectives:
            dirs.extend([obj.direction] * len(obj.concurrencies))
        return dirs


def default_objectives(constraints: Constraints, concurrencies: list[int]) -> list[Objective]:
    metric = "goodput_tok_s" if constraints.latency_caps_set() else "output_tok_s"
    return [Objective(metric=metric, concurrencies=list(concurrencies), direction="max")]


def _parse_ms(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower()
    if text.endswith("ms"):
        return float(text[:-2])
    if text.endswith("s"):
        return float(text[:-1]) * 1000.0
    return float(text)


def goal_from_mapping(data: dict[str, Any]) -> Goal:
    model = data.get("model") or {}
    engine = data.get("engine") or {}
    workload = data.get("workload") or {}
    goal = data.get("goal") or {}
    raw_constraints = goal.get("constraints") or {}
    constraints = Constraints(
        ttft_p99_ms=_parse_ms(raw_constraints.get("ttft_p99_ms")),
        itl_p99_ms=_parse_ms(raw_constraints.get("itl_p99_ms")),
        max_vram_gb=(
            float(raw_constraints["max_vram_gb"])
            if raw_constraints.get("max_vram_gb") is not None
            else None
        ),
        min_top1_match=float(raw_constraints.get("min_top1_match", 0.985)),
        max_kl_div=float(raw_constraints.get("max_kl_div", 0.008)),
    )
    concurrencies = [int(c) for c in workload.get("concurrencies") or [1, 8, 32]]
    raw_objectives = goal.get("objectives")
    if raw_objectives:
        objectives = [
            Objective(
                metric=str(item["metric"]),
                concurrencies=[int(c) for c in item.get("concurrencies") or concurrencies],
                direction=str(item.get("direction", "max")),
            )
            for item in raw_objectives
        ]
    else:
        objectives = default_objectives(constraints, concurrencies)
    _reject_overlap(constraints, objectives)
    search = data.get("search_space") or {}
    agent = data.get("agent") or {}
    include = [str(name) for name in engine.get("include") or engine.get("allowed") or []]
    return Goal(
        model_id=str(model.get("id") or model.get("path") or ""),
        dtype=str(model.get("dtype") or "bfloat16"),
        pin_to_shm=bool(model.get("pin_to_shm", True)),
        tensor_parallel=int(model.get("tensor_parallel") or 1),
        engine_selection=str(engine.get("selection") or "auto"),
        engine_include=include,
        baseline_engine=engine.get("baseline"),
        allowed_engines=[str(name) for name in engine.get("allowed") or []],
        port=int(engine.get("port") or 8000),
        gpus=[int(g) for g in engine.get("gpus") or []],
        workload=str(workload.get("preset") or workload.get("path") or "chat-medium"),
        concurrencies=concurrencies,
        constraints=constraints,
        objectives=objectives,
        search=SearchSpace(
            tune_cli_flags=bool(search.get("tune_cli_flags", True)),
            tune_kernel_configs=bool(search.get("tune_kernel_configs", True)),
            write_custom_kernels=bool(search.get("write_custom_kernels", True)),
            allow_quantization=bool(search.get("allow_quantization", False)),
            allow_speculative=bool(search.get("allow_speculative", False)),
        ),
        agent_command=agent.get("command"),
        step_timeout_sec=int(agent.get("step_timeout_sec") or 300),
        max_hours=float(agent.get("max_hours") or 8),
        prompt_tokens=int(workload.get("prompt_tokens") or 0),
        new_tokens=int(workload.get("new_tokens") or 0),
        quality_prompts=int(goal.get("quality_prompts") or 32),
    )


def _reject_overlap(constraints: Constraints, objectives: list[Objective]) -> None:
    constrained = set()
    if constraints.ttft_p99_ms is not None:
        constrained.add("ttft_p99_ms")
    if constraints.itl_p99_ms is not None:
        constrained.add("itl_p99_ms")
    if constraints.max_vram_gb is not None:
        constrained.add("vram_gb")
    for obj in objectives:
        if obj.metric in constrained:
            raise ValueError(
                f"{obj.metric} is both a constraint and an objective. "
                "Pick one. Constraints reset a commit. Objectives form the frontier."
            )
        if obj.direction not in {"max", "min"}:
            raise ValueError(f"objective direction must be max or min, got {obj.direction}")


def load_goal(path: Path) -> Goal:
    data = yaml.safe_load(path.read_text()) or {}
    goal = goal_from_mapping(data)
    if not goal.model_id:
        raise ValueError(f"{path} is missing model.id")
    return goal


def dump_goal(goal: Goal, path: Path) -> None:
    payload = {
        "model": {
            "id": goal.model_id,
            "dtype": goal.dtype,
            "pin_to_shm": goal.pin_to_shm,
            "tensor_parallel": goal.tensor_parallel,
        },
        "engine": {
            "selection": goal.engine_selection,
            "include": goal.engine_include,
            "baseline": goal.baseline_engine,
            "allowed": goal.allowed_engines,
            "port": goal.port,
            "gpus": goal.gpus,
        },
        "workload": {
            "preset": goal.workload,
            "concurrencies": goal.concurrencies,
            "prompt_tokens": goal.prompt_tokens,
            "new_tokens": goal.new_tokens,
        },
        "goal": {
            "constraints": {
                "ttft_p99_ms": goal.constraints.ttft_p99_ms,
                "itl_p99_ms": goal.constraints.itl_p99_ms,
                "max_vram_gb": goal.constraints.max_vram_gb,
                "min_top1_match": goal.constraints.min_top1_match,
                "max_kl_div": goal.constraints.max_kl_div,
            },
            "objectives": [
                {
                    "metric": obj.metric,
                    "concurrencies": obj.concurrencies,
                    "direction": obj.direction,
                }
                for obj in goal.objectives
            ],
            "quality_prompts": goal.quality_prompts,
        },
        "search_space": {
            "tune_cli_flags": goal.search.tune_cli_flags,
            "tune_kernel_configs": goal.search.tune_kernel_configs,
            "write_custom_kernels": goal.search.write_custom_kernels,
            "allow_quantization": goal.search.allow_quantization,
            "allow_speculative": goal.search.allow_speculative,
        },
        "agent": {
            "command": goal.agent_command,
            "step_timeout_sec": goal.step_timeout_sec,
            "max_hours": goal.max_hours,
        },
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
