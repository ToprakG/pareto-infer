"""What each serving engine can actually run, and which ones this goal should try."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field

from pareto_infer.hardware import Hardware
from pareto_infer.model_info import ModelInfo

OPEN = "transformers"


@dataclass(frozen=True)
class EngineSpec:
    name: str
    module: str
    min_cc: tuple[int, int]
    fp8_min_cc: tuple[int, int]
    architectures: frozenset[str] | str
    quantizations: frozenset[str]
    features: frozenset[str]
    supports_tp: bool
    launch_summary: str


@dataclass
class Verdict:
    name: str
    supported: bool
    installed: bool
    fit_score: float
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "supported": self.supported,
            "installed": self.installed,
            "fit_score": self.fit_score,
            "reasons": self.reasons,
            "notes": self.notes,
        }


@dataclass
class Selection:
    baseline: str | None
    allowed: list[str]
    verdicts: list[Verdict]

    def to_json(self) -> dict:
        return {
            "selection": "auto",
            "baseline": self.baseline,
            "allowed": self.allowed,
            "verdicts": [verdict.to_json() for verdict in self.verdicts],
        }


REGISTRY: dict[str, EngineSpec] = {
    "vllm": EngineSpec(
        name="vllm",
        module="vllm",
        min_cc=(7, 0),
        fp8_min_cc=(8, 9),
        architectures=OPEN,
        quantizations=frozenset({"bf16", "fp16", "fp8", "awq", "gptq", "int8", "int4"}),
        features=frozenset(
            {
                "chunked_prefill",
                "cuda_graph",
                "prefix_caching",
                "lora",
                "speculative",
                "structured_outputs",
                "tool_calling",
                "tensor_parallel",
            }
        ),
        supports_tp=True,
        launch_summary="python -m vllm.entrypoints.openai.api_server",
    ),
    "sglang": EngineSpec(
        name="sglang",
        module="sglang",
        min_cc=(8, 0),
        fp8_min_cc=(8, 9),
        architectures=OPEN,
        quantizations=frozenset({"bf16", "fp16", "fp8", "awq", "gptq", "int4", "modelopt_mixed", "modelopt" }),
        features=frozenset(
            {
                "chunked_prefill",
                "cuda_graph",
                "radix_cache",
                "speculative",
                "constrained_decoding",
                "tensor_parallel",
            }
        ),
        supports_tp=True,
        launch_summary="python -m sglang.launch_server",
    ),
    "trtllm": EngineSpec(
        name="trtllm",
        module="tensorrt_llm",
        min_cc=(8, 0),
        fp8_min_cc=(8, 9),
        architectures=frozenset(
            {
                "LlamaForCausalLM",
                "Qwen2ForCausalLM",
                "Qwen2MoeForCausalLM",
                "MistralForCausalLM",
                "MixtralForCausalLM",
                "GemmaForCausalLM",
                "Gemma2ForCausalLM",
                "Phi3ForCausalLM",
            }
        ),
        quantizations=frozenset({"bf16", "fp16", "fp8", "awq", "int8", "int4"}),
        features=frozenset({"inflight_batching", "paged_kv", "tensor_parallel", "speculative"}),
        supports_tp=True,
        launch_summary="trtllm-serve",
    ),
}


def known_engines() -> list[str]:
    return list(REGISTRY)


def is_installed(spec: EngineSpec) -> bool:
    if spec.name == "trtllm":
        return importlib.util.find_spec("tensorrt_llm") is not None
    return importlib.util.find_spec(spec.module) is not None


def assess(
    spec: EngineSpec,
    model: ModelInfo,
    hardware: Hardware,
    *,
    prompt_tokens: int,
    workload: str,
) -> Verdict:
    reasons: list[str] = []
    notes: list[str] = []
    cc = _min_cc(hardware)
    if not hardware.gpus:
        reasons.append("No CUDA GPU was discovered, so this engine cannot be launched.")
    elif cc < spec.min_cc:
        reasons.append(
            f"{spec.name} wants compute capability {spec.min_cc[0]}.{spec.min_cc[1]} or newer. "
            f"This machine is sm{cc[0]}{cc[1]}."
        )
    quant = model.quant_family()
    if quant not in spec.quantizations:
        reasons.append(
            f"{spec.name} has no serving path for {quant} weights. "
            f"It supports {sorted(spec.quantizations)}."
        )
    if quant == "fp8" and hardware.gpus and cc < spec.fp8_min_cc:
        reasons.append(
            f"FP8 weights on sm{cc[0]}{cc[1]} are outside {spec.name}'s supported GPU range "
            f"(needs sm{spec.fp8_min_cc[0]}{spec.fp8_min_cc[1]} or newer)."
        )
    if isinstance(spec.architectures, frozenset):
        if not model.architectures:
            reasons.append(
                f"The model architecture could not be read, so {spec.name} cannot be verified. "
                "It only launches architectures with a first-party builder."
            )
        else:
            missing = [arch for arch in model.architectures if arch not in spec.architectures]
            if missing:
                reasons.append(
                    f"{spec.name} has no first-party builder for {', '.join(missing)}. "
                    "Pick an engine that loads this Transformers architecture, or export a supported checkpoint."
                )
    elif not model.architectures:
        notes.append("Architecture was not in config.json. Treated as a Transformers model.")
    installed = is_installed(spec)
    if not installed:
        notes.append(f"The {spec.module} package is not installed. The engine stays eligible but cannot be benchmarked yet.")
    score = 0.0 if reasons else _fit(spec, workload, prompt_tokens, quant)
    return Verdict(
        name=spec.name,
        supported=not reasons,
        installed=installed,
        fit_score=score,
        reasons=reasons,
        notes=notes,
    )


def select(
    model: ModelInfo,
    hardware: Hardware,
    *,
    prompt_tokens: int,
    workload: str,
    include: list[str] | None = None,
    smokes: dict[str, float] | None = None,
) -> Selection:
    """Pick every compatible engine. `include` restricts the registry. It does not skip the check."""
    smokes = smokes or {}
    wanted = include or list(REGISTRY)
    unknown = [name for name in wanted if name not in REGISTRY]
    verdicts: list[Verdict] = []
    for name in unknown:
        verdicts.append(
            Verdict(
                name=name,
                supported=False,
                installed=False,
                fit_score=0.0,
                reasons=[f"No adapter is registered for {name!r}. Known engines: {', '.join(REGISTRY)}."],
            )
        )
    for name in wanted:
        spec = REGISTRY.get(name)
        if spec is None:
            continue
        verdict = assess(spec, model, hardware, prompt_tokens=prompt_tokens, workload=workload)
        if name in smokes and verdict.supported:
            verdict.notes.append(f"Smoke goodput {smokes[name]:.1f} tok/s.")
            verdict.fit_score += smokes[name] / 1000.0
        verdicts.append(verdict)
    supported = [verdict for verdict in verdicts if verdict.supported]
    supported.sort(key=lambda verdict: (verdict.name in smokes, verdict.fit_score), reverse=True)
    # Installed engines win the baseline when scores tie, so we do not baseline an absent package
    # ahead of one that can actually boot.
    supported.sort(key=lambda verdict: (verdict.installed, verdict.name in smokes, verdict.fit_score), reverse=True)
    allowed = [verdict.name for verdict in supported]
    baseline = allowed[0] if allowed else None
    return Selection(baseline=baseline, allowed=allowed, verdicts=verdicts)


def _min_cc(hardware: Hardware) -> tuple[int, int]:
    if not hardware.gpus:
        return (0, 0)
    return min(gpu.compute_capability for gpu in hardware.gpus)


def _fit(spec: EngineSpec, workload: str, prompt_tokens: int, quant: str) -> float:
    score = 1.0
    if prompt_tokens >= 2048 and "chunked_prefill" in spec.features:
        score += 2.0
    if workload == "rag-long" and ("radix_cache" in spec.features or "prefix_caching" in spec.features):
        score += 2.0
    if workload in {"chat-short", "chat-medium"} and "cuda_graph" in spec.features:
        score += 1.0
    if quant == "fp8" and "fp8" in spec.quantizations:
        score += 1.0
    if workload == "code-gen" and (
        "constrained_decoding" in spec.features or "structured_outputs" in spec.features
    ):
        score += 1.0
    return score
