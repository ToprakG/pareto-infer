"""Resolve the user's goal into a repo an agent can open."""

from __future__ import annotations

import json
from pathlib import Path

from pareto_infer.engines.registry import select
from pareto_infer.hardware import Hardware, apply_ceilings, detect_hardware, save_hardware
from pareto_infer.model_info import ModelInfo, load_model_info
from pareto_infer.spec import Constraints, Goal, SearchSpace, default_objectives, dump_goal
from pareto_infer.storage.database import CandidateRow, Database
from pareto_infer.storage.git_store import GitStore
from pareto_infer.templates import GLM_FLASH_MODEL, PROGRAM, TARGET_PLUGIN, engine_config
from pareto_infer.workload import PRESETS, materialize


def initialize(
    root: Path,
    *,
    model: str,
    workload: str = "chat-medium",
    ttft_p99_ms: float | None = None,
    itl_p99_ms: float | None = None,
    max_vram_gb: float | None = None,
    include_engines: list[str] | None = None,
    hardware: Hardware | None = None,
    model_info: ModelInfo | None = None,
    tensor_parallel: int | None = None,
    concurrencies: list[int] | None = None,
    port: int = 8000,
    eager_prefill: bool = False,
) -> Goal:
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    concurrencies = concurrencies or [1, 8, 32]
    if min(concurrencies) < 1 or len(set(concurrencies)) != len(concurrencies):
        raise ValueError("concurrencies must be positive and unique")
    root.mkdir(parents=True, exist_ok=True)
    pareto = root / ".pareto"
    if (pareto / "state.db").exists():
        raise FileExistsError(f"{pareto / 'state.db'} already exists. Pass a fresh directory or delete .pareto.")
    if Path(model).expanduser().exists():
        model = str(Path(model).expanduser().resolve())
    info = model_info or load_model_info(model)
    machine = hardware if hardware is not None else detect_hardware()
    machine = apply_ceilings(machine, info.streamed_gb, machine.measured_copy_gbps or machine.sheet_bandwidth_gbps)
    preset = PRESETS.get(workload, {})
    prompt_tokens = int(preset.get("prompt_tokens") or 512)
    bundle = materialize(workload, root)
    prompt_tokens = bundle.prompt_tokens or prompt_tokens
    selection = select(
        info,
        machine,
        prompt_tokens=prompt_tokens,
        workload=workload if workload in PRESETS else bundle.name,
        include=include_engines or None,
    )
    for verdict in selection.verdicts:
        if verdict.supported and verdict.installed:
            verdict.notes.append(
                "Init did not boot this engine. The first screen is the smoke, once the weights are on disk."
            )
    if selection.baseline is None:
        explained = "; ".join(
            f"{verdict.name}: {'; '.join(verdict.reasons)}"
            for verdict in selection.verdicts
            if not verdict.supported
        )
        raise RuntimeError(f"No compatible engine for this model on this machine. {explained}")
    tp = _fit_tp(info, machine) if tensor_parallel is None else tensor_parallel
    if not 1 <= tp <= len(machine.gpus):
        raise ValueError("tensor parallel must fit the available GPU count")
    if model == GLM_FLASH_MODEL and (tp != 2 or selection.baseline != "sglang"):
        raise ValueError("This GLM checkpoint requires the SGLang TP2 profile")
    if eager_prefill and (selection.baseline != "sglang" or model == GLM_FLASH_MODEL):
        raise ValueError("eager prefill requires SGLang outside the fixed GLM profile")
    if model != GLM_FLASH_MODEL and info.streamed_gb and info.streamed_gb * 1.3 > min(gpu.vram_gb for gpu in machine.gpus) * tp - 4:
        raise ValueError("model weights and runtime headroom exceed available VRAM")
    constraints = Constraints(ttft_p99_ms=ttft_p99_ms, itl_p99_ms=itl_p99_ms, max_vram_gb=max_vram_gb)
    goal = Goal(
        model_id=model,
        dtype=info.dtype or "bfloat16",
        pin_to_shm=True,
        tensor_parallel=tp,
        engine_selection="auto",
        engine_include=list(include_engines or []),
        baseline_engine=selection.baseline,
        allowed_engines=selection.allowed,
        port=port,
        gpus=[gpu.index for gpu in machine.gpus],
        workload=workload,
        concurrencies=concurrencies,
        constraints=constraints,
        objectives=default_objectives(constraints, concurrencies),
        search=SearchSpace(),
        agent_command=None,
        step_timeout_sec=300,
        max_hours=8,
        prompt_tokens=bundle.prompt_tokens,
        new_tokens=bundle.new_tokens,
    )
    dump_goal(goal, root / "pareto.yaml")
    (root / "program.md").write_text(PROGRAM)
    target = root / "target"
    target.mkdir(parents=True, exist_ok=True)
    (target / "engine_config.yaml").write_text(
        engine_config(selection.baseline, tp, goal.dtype, model_id=model, eager_prefill=eager_prefill)
    )
    (target / "plugin.py").write_text(TARGET_PLUGIN)
    (target / "kernel_configs").mkdir(exist_ok=True)
    (target / "kernel_configs" / ".gitkeep").write_text("")
    save_hardware(machine, pareto / "hardware.json")
    (pareto / "model.json").write_text(
        json.dumps(
            {
                "model_id": info.model_id,
                "architectures": list(info.architectures),
                "dtype": info.dtype,
                "quant_method": info.quant_method,
                "streamed_gb": info.streamed_gb,
                "source": info.source,
                "notes": info.notes,
            },
            indent=2,
        )
        + "\n"
    )
    (pareto / "engines.json").write_text(json.dumps(selection.to_json(), indent=2) + "\n")
    git = GitStore(root)
    git.ensure_repo()
    (root / ".gitignore").write_text(".pareto/\n.env\nPROMPT.md\nresults.tsv\n.venv/\n")
    sha = git.commit(
        ["pareto.yaml", "program.md", "target", ".gitignore"],
        "baseline candidate",
    )
    db = Database(pareto / "state.db")
    db.save_verdicts([verdict.to_json() for verdict in selection.verdicts])
    ref = "refs/pareto/candidate-0000"
    git.update_ref(ref, sha)
    db.insert_candidate(
        CandidateRow(
            id="candidate-0000",
            experiment_id=None,
            parent_id=None,
            git_ref=ref,
            commit_sha=sha,
            engine=selection.baseline,
            tensor_parallel=tp,
            status="archived",
            feasible=False,
            uncertainty=0.0,
            vector=[],
            manifest={"note": "baseline commit. Measured separately before the first experiment."},
        )
    )
    db.close()
    return goal


def _fit_tp(info: ModelInfo, hardware: Hardware) -> int:
    if not hardware.gpus or not info.streamed_gb:
        return 1
    per = min(gpu.vram_gb for gpu in hardware.gpus)
    needed = info.streamed_gb * 1.3
    if needed <= per - 4:
        return 1
    gpus = len(hardware.gpus)
    tp = 1
    while tp < gpus and needed > (per * tp) - 4:
        tp += 1
    return tp
