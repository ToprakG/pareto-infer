"""Read a model's architecture and quantization without loading its weights."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen


DTYPE_BYTES = {
    "bfloat16": 2,
    "float16": 2,
    "fp16": 2,
    "bf16": 2,
    "float32": 4,
    "fp8": 1,
    "float8": 1,
    "int8": 1,
    "int4": 0.5,
    "awq": 0.5,
    "gptq": 0.5,
}


@dataclass
class ModelInfo:
    model_id: str
    architectures: tuple[str, ...]
    dtype: str
    quant_method: str | None
    local_path: str | None
    param_billion: float | None
    streamed_gb: float | None
    source: str
    notes: list[str]

    def quant_family(self) -> str:
        if self.quant_method:
            method = self.quant_method.lower()
            if "awq" in method:
                return "awq"
            if "gptq" in method:
                return "gptq"
            if "fp8" in method or "float8" in method:
                return "fp8"
            if "int4" in method or "4bit" in method:
                return "int4"
            if "int8" in method or "8bit" in method:
                return "int8"
            return method
        dtype = self.dtype.lower()
        if "float8" in dtype or dtype == "fp8":
            return "fp8"
        if "float16" in dtype or dtype == "fp16":
            return "fp16"
        return "bf16"


def estimate_params(config: dict) -> float | None:
    """Rough parameter count for a Llama-like decoder. None when the shape is missing."""
    try:
        hidden = int(config["hidden_size"])
        layers = int(config["num_hidden_layers"])
        intermediate = int(config["intermediate_size"])
        vocab = int(config["vocab_size"])
        heads = int(config["num_attention_heads"])
        kv = int(config.get("num_key_value_heads", heads))
    except (KeyError, TypeError, ValueError):
        return None
    head_dim = hidden // heads
    qkv = hidden * (heads + 2 * kv) * head_dim
    out = hidden * hidden
    mlp = 3 * hidden * intermediate
    per_layer = qkv + out + mlp
    # Embeddings are gathered, not streamed. Count them in the resident total only.
    resident = layers * per_layer + vocab * hidden
    return resident / 1e9


def from_config(config: dict, model_id: str, source: str, local_path: str | None = None) -> ModelInfo:
    architectures = tuple(config.get("architectures") or [])
    dtype = str(config.get("torch_dtype") or config.get("dtype") or "bfloat16")
    quant = None
    qconf = config.get("quantization_config") or {}
    if isinstance(qconf, dict):
        quant = qconf.get("quant_method") or qconf.get("quant_algo")
    params = estimate_params(config)
    family = ModelInfo(
        model_id=model_id,
        architectures=architectures,
        dtype=dtype,
        quant_method=str(quant) if quant else None,
        local_path=local_path,
        param_billion=params,
        streamed_gb=None,
        source=source,
        notes=[],
    )
    family.streamed_gb = _streamed_gb(config, family)
    if not architectures:
        family.notes.append("config.json has no architectures field.")
    return family


def _streamed_gb(config: dict, info: ModelInfo) -> float | None:
    if info.param_billion is None:
        return None
    try:
        vocab = int(config["vocab_size"])
        hidden = int(config["hidden_size"])
    except (KeyError, TypeError, ValueError):
        embed_b = 0.0
    else:
        embed_b = vocab * hidden / 1e9
    streamed_b = max(info.param_billion - embed_b, 0.0)
    width = DTYPE_BYTES.get(info.quant_family(), DTYPE_BYTES.get(info.dtype.lower(), 2))
    return streamed_b * width


def load_model_info(model_id: str, opener=None) -> ModelInfo:
    path = Path(model_id)
    if path.is_dir() and (path / "config.json").exists():
        config = json.loads((path / "config.json").read_text())
        return from_config(config, model_id, source="local", local_path=str(path))
    cached = _hf_cache_config(model_id)
    if cached is not None:
        config = json.loads(cached.read_text())
        return from_config(config, model_id, source="hf-cache", local_path=str(cached.parent))
    fetch = opener or urlopen
    url = f"https://huggingface.co/{model_id}/resolve/main/config.json"
    try:
        request = Request(url, headers={"User-Agent": "pareto-infer"})
        with fetch(request, timeout=20) as response:
            config = json.loads(response.read().decode())
    except Exception as exc:  # network, 404, JSON
        return ModelInfo(
            model_id=model_id,
            architectures=(),
            dtype="bfloat16",
            quant_method=None,
            local_path=None,
            param_billion=None,
            streamed_gb=None,
            source="unresolved",
            notes=[f"Could not read config.json for {model_id}: {exc}"],
        )
    return from_config(config, model_id, source="huggingface")


def _hf_cache_config(model_id: str) -> Path | None:
    safe = "models--" + model_id.replace("/", "--")
    root = Path.home() / ".cache" / "huggingface" / "hub" / safe / "snapshots"
    if not root.is_dir():
        return None
    configs = sorted(root.glob("*/config.json"))
    return configs[-1] if configs else None
