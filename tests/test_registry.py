from pareto_infer.engines.registry import REGISTRY, select
from pareto_infer.hardware import Gpu, Hardware
from pareto_infer.model_info import ModelInfo


def _model(**kwargs) -> ModelInfo:
    base = dict(
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        architectures=("LlamaForCausalLM",),
        dtype="bfloat16",
        quant_method=None,
        local_path=None,
        param_billion=70,
        streamed_gb=140,
        source="test",
        notes=[],
    )
    base.update(kwargs)
    return ModelInfo(**base)


def _gpu(major=9, minor=0, count=1) -> Hardware:
    return Hardware(
        gpus=[Gpu(index=i, name="NVIDIA H100", vram_gb=80, compute_capability=(major, minor)) for i in range(count)]
    )


def test_auto_selects_every_compatible_engine():
    selection = select(_model(), _gpu(), prompt_tokens=512, workload="chat-medium")
    assert selection.baseline == "vllm"
    assert selection.allowed == ["vllm", "sglang", "trtllm"]
    assert all(verdict.supported for verdict in selection.verdicts)


def test_fp8_on_ampere_is_excluded_with_a_reason():
    selection = select(
        _model(quant_method="fp8", dtype="float8"),
        _gpu(8, 0),
        prompt_tokens=512,
        workload="chat-medium",
    )
    assert selection.baseline is None
    assert selection.allowed == []
    for verdict in selection.verdicts:
        assert verdict.supported is False
        assert any("FP8" in reason for reason in verdict.reasons)


def test_unknown_architecture_excludes_only_trtllm():
    selection = select(
        _model(architectures=("FooForCausalLM",)),
        _gpu(),
        prompt_tokens=512,
        workload="chat-medium",
    )
    by_name = {verdict.name: verdict for verdict in selection.verdicts}
    assert by_name["vllm"].supported
    assert by_name["sglang"].supported
    assert by_name["trtllm"].supported is False
    assert "FooForCausalLM" in by_name["trtllm"].reasons[0]
    assert "trtllm" in REGISTRY
