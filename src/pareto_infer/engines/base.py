"""Launch commands for the engines the registry knows about."""

from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path


class EngineAdapter(ABC):
    name: str

    @abstractmethod
    def command(self, model_path: str, config: dict, port: int, gpus: list[int]) -> list[str]:
        raise NotImplementedError

    def environment(self, config: dict, gpus: list[int]) -> dict[str, str]:
        env = os.environ.copy()
        extra = config.get("env") or {}
        env.update({str(key): str(value) for key, value in extra.items()})
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in gpus)
        return env


class VLLMAdapter(EngineAdapter):
    name = "vllm"

    def command(self, model_path: str, config: dict, port: int, gpus: list[int]) -> list[str]:
        args = config.get("args") or {}
        tp = int(config.get("tensor_parallel") or 1)
        cmd = [
            _python(),
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model_path,
            "--port",
            str(port),
            "--served-model-name",
            "default",
            "--tensor-parallel-size",
            str(tp),
        ]
        mapping = {
            "dtype": "--dtype",
            "gpu_memory_utilization": "--gpu-memory-utilization",
            "max_num_seqs": "--max-num-seqs",
            "max_num_batched_tokens": "--max-num-batched-tokens",
            "kv_cache_dtype": "--kv-cache-dtype",
            "quantization": "--quantization",
        }
        for key, flag in mapping.items():
            if key in args and args[key] is not None:
                cmd.extend([flag, str(args[key])])
        if "enable_chunked_prefill" in args:
            enabled = args["enable_chunked_prefill"]
            if type(enabled) is not bool:
                raise ValueError("enable_chunked_prefill must be a boolean")
            cmd.append("--enable-chunked-prefill" if enabled else "--no-enable-chunked-prefill")
        return cmd


class SGLangAdapter(EngineAdapter):
    name = "sglang"

    def command(self, model_path: str, config: dict, port: int, gpus: list[int]) -> list[str]:
        args = config.get("args") or {}
        tp = int(config.get("tensor_parallel") or 1)
        cmd = [
            _python(),
            "-m",
            "sglang.launch_server",
            "--model-path",
            model_path,
            "--port",
            str(port),
            "--tp",
            str(tp),
            "--served-model-name",
            "default",
        ]
        if "gemma-4-31b-it" in model_path.lower():
            cmd.extend(["--context-length", "8192"])
        # The pinned TP2 image supplies the compatible SM120 kernels.
        if "glm-5.3-flash-w4a16-nvfp4-k32-experts-fp8-wo" in model_path.lower():
            cmd.extend([
                "--enable-multimodal", "--image-processor-backend", "torchvision",
                "--mm-preprocessing-device", "cpu", "--quantization", "modelopt_mixed",
                "--moe-runner-backend", "flashinfer_cutlass", "--disable-shared-experts-fusion",
                "--disable-custom-all-reduce", "--attention-backend", "dsa",
                "--linear-attn-backend", "triton", "--context-length", "8192",
                "--max-total-tokens", "16384", "--kv-cache-dtype", "fp8_e4m3",
                "--max-prefill-tokens", "4096", "--max-mamba-cache-size", "28",
                "--mamba-ssm-dtype", "bfloat16",
                "--cuda-graph-backend-prefill", "breakable", "--cuda-graph-bs-prefill", "64", "128",
                "--cuda-graph-backend-decode", "full", "--cuda-graph-bs-decode", "1", "2", "3", "4",
                "--dsa-prefill-backend", "flashinfer_sparse_mla",
                "--dsa-decode-backend", "flashinfer_sparse_mla",
                "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "3",
                "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
                "--reasoning-parser", "glm45", "--tool-call-parser", "glm47",
            ])
        mapping = {
            "dtype": "--dtype",
            "mem_fraction_static": "--mem-fraction-static",
            "max_running_requests": "--max-running-requests",
            "chunked_prefill_size": "--chunked-prefill-size",
            "attention_backend": "--attention-backend",
            "kv_cache_dtype": "--kv-cache-dtype",
            "cuda_graph_backend_prefill": "--cuda-graph-backend-prefill",
            "cuda_graph_backend_decode": "--cuda-graph-backend-decode",
            "cuda_graph_max_bs_decode": "--cuda-graph-max-bs-decode",
            "max_prefill_tokens": "--max-prefill-tokens",
            "max_total_tokens": "--max-total-tokens",
            "schedule_policy": "--schedule-policy",
            "schedule_conservativeness": "--schedule-conservativeness",
            "torch_compile_max_bs": "--torch-compile-max-bs",
            "min_free_slots_delay": "--min-free-slots-delay",
        }
        for key, flag in mapping.items():
            if key in args and args[key] is not None:
                cmd.extend([flag, str(args[key])])
        for key in ("enable_mixed_chunk", "enable_torch_compile"):
            if args.get(key) is True:
                cmd.append("--" + key.replace("_", "-"))
        return cmd


class TRTLLMAdapter(EngineAdapter):
    name = "trtllm"

    def command(self, model_path: str, config: dict, port: int, gpus: list[int]) -> list[str]:
        binary = "trtllm-serve"
        tp = int(config.get("tensor_parallel") or 1)
        return [binary, model_path, "--port", str(port), "--tp_size", str(tp)]


ADAPTERS: dict[str, EngineAdapter] = {
    "vllm": VLLMAdapter(),
    "sglang": SGLangAdapter(),
    "trtllm": TRTLLMAdapter(),
}


def _python() -> str:
    return os.environ.get("PARETO_PYTHON", sys.executable)


def load_engine_config(worktree: Path) -> dict:
    import yaml

    path = worktree / "target" / "engine_config.yaml"
    if not path.exists():
        raise FileNotFoundError("target/engine_config.yaml is missing")
    data = yaml.safe_load(path.read_text()) or {}
    if "engine" not in data:
        raise ValueError("target/engine_config.yaml has no engine field")
    return data
