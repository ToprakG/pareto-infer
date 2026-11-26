PROGRAM = """# pareto-infer

You are the research agent for one experiment. The supervisor decides whether it is kept. You do not.

The user already set the goal in `pareto.yaml`: the model, the workload, and the SLOs. Compatible engines were chosen by the capability registry and written to `.pareto/engines.json`. You may switch `target/engine_config.yaml` among `engine.allowed` only.

## What you do

1. Read `PROMPT.md` for the parent candidate, the open stage, and the research brief.
2. Read `.pareto/research/brief.md` if you need the papers and repositories the harness fetched. You may run `pareto-infer research "a specific query"` to refresh that brief. Cite only entries that are in the brief.
3. Edit only files under `target/`.
4. Write `target/hypothesis.yaml` with `parent_id`, `stage`, `target`, `expected`, and `change`. Use the stage selected in `PROMPT.md`.
5. Commit those files. Stop.

## GPUs

The supervisor owns GPU rental, server launch, benchmarking, and cleanup.

## What you do not do

- Do not edit `pareto.yaml`, `program.md`, the workload, or anything in `src/`.
- Do not launch the server, run the benchmark, or declare the experiment a success.
- Do not invent papers, repositories, or token rates that are not in the brief or in `.pareto/hardware.json`.
- The batch-one decode estimate describes batch one. Use the workload-specific throughput ceiling for batched results.

Any coding agent can do this. The harness does not care which one, as long as the commit follows these rules.
"""


TARGET_PLUGIN = '''"""Loaded in the server process before workers start."""


def apply(engine: str) -> None:
    """Replace a layer or register a kernel. The baseline is a no-op."""
    return None
'''


GLM_FLASH_MODEL = "ormandj/GLM-5.3-Flash-W4A16-NVFP4-K32-Experts-FP8-WO"


def engine_config(engine: str, tensor_parallel: int, dtype: str, *, model_id: str = "",
                  eager_prefill: bool = False) -> str:
    if engine == "sglang":
        args = {
            "dtype": dtype,
            "mem_fraction_static": 0.88,
            "max_running_requests": 32,
            "chunked_prefill_size": 8192,
        }
    elif engine == "trtllm":
        args = {"dtype": dtype}
    else:
        args = {
            "gpu_memory_utilization": 0.9,
            "max_num_seqs": 32,
            "max_num_batched_tokens": 8192,
            "enable_chunked_prefill": True,
        }
    if model_id == GLM_FLASH_MODEL:
        args = {"dtype": dtype, "mem_fraction_static": 0.99,
                "max_running_requests": 4, "chunked_prefill_size": 4096}
    if eager_prefill:
        args["cuda_graph_backend_prefill"] = "disabled"
    import yaml

    return yaml.safe_dump(
        {"engine": engine or "vllm", "tensor_parallel": tensor_parallel, "args": args, "env": {}},
        sort_keys=False,
    )
