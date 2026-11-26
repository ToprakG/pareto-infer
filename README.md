# Pareto Infer

An autonomous research loop for LLM inference. Give a coding agent a serving engine, a fixed workload, and a GPU budget. It can tune a scheduler setting, change the engine source, or implement a kernel. Pareto Infer measures each change against the same workload and keeps the configurations that pass the quality and performance checks.

**Gemma 4 31B on one RTX PRO 6000 Blackwell went from 313.9 to 453.3 output tokens/s (+44.4%).** The search kept three of eleven experiments. The final improvement came from a source patch selecting cuBLASLt during SGLang scheduler initialization.

![All eleven Gemma experiments, showing screens, confirmation trials, rejected attempts and retained throughput](benchmarks/gemma-4-31b/progress.svg)

## What made Gemma faster?

| Retained change | Three measured trials (output tok/s) | Mean |
| --- | --- | ---: |
| Pinned SGLang baseline | 316.0 · 318.4 · 307.3 | 313.9 |
| Raise static memory fraction to 0.92 and wait for six free slots before refill | 423.8 · 416.8 · 420.2 | 420.3 |
| Enable mixed chunked prefill | 430.7 · 425.1 · 421.9 | 425.9 |
| Select cuBLASLt for BF16 Gemma 4 on SM120 | 457.8 · 454.7 · 447.5 | **453.3** |

This run used SGLang 0.5.19, BF16, the synthetic `chat-short` workload, 32 concurrent requests and 64 output tokens per request. The client ran on the GPU host. Each screen used a 40-second timed window after warm-up. Confirmation used three trials and checked greedy outputs and top-k log probabilities on 32 prompts. The chart shows trial means for retained configurations. The supervisor's variability-adjusted score improved by 1.45×. The run ended at its time budget below the 2× target.

The first experiment deliberately replayed a previously inconclusive attention patch. The agent then received the best configuration from an earlier run as a lead and remeasured it. The reported gain covers this workload and concurrency; generalization to unseen traffic is unverified.

[Trial data](benchmarks/gemma-4-31b/results.json) · [Winning engine configuration](benchmarks/gemma-4-31b/engine_config.yaml) · [Winning source patch](benchmarks/gemma-4-31b/engine.patch) · [Pinned SGLang revision](https://github.com/sgl-project/sglang/commit/0bcd822377da7b5718e674eaf9c870d349424dd1)

## How the loop works

1. **Measure the parent.** Freeze prompts, load, quality checks and objectives. Profile the baseline or selected candidate and show the agent kernel timings, batch sizes and queue depth.
2. **Change one idea.** Give the agent an isolated worktree and a pinned upstream checkout. It chooses the experiment and records its hypothesis. Cached source and build artifacts keep later trials from reinstalling the engine.
3. **Screen on the GPU.** SGLang Triton decode edits can first replay captured shapes, strides and KV indices against the parent with a numerical check. The full serving benchmark measures throughput, latency and quality.
4. **Confirm and iterate.** Retain feasible Pareto improvements. For an uncertain comparison, replay the same prompt arrivals against parent and candidate when time permits. The next experiment starts from an archived configuration with its evidence.
5. **Stop at the budget.** Report the best confirmed result and whether the target was reached. A held-out validation command is available before exporting a deployment bundle.

### Why time a kernel separately?

In experiment 1, the one-stage grouped attention patch sped up the batch-32, width-512 case by 6.5%. Both batch-one cases slowed down. Across the full workload the patch averaged 309.9 output tok/s against the 313.9 baseline, so the supervisor discarded it.

![Parent and candidate CUDA timings on four actual decode shapes, in microseconds](benchmarks/gemma-4-31b/replay.svg)

## Quick start

Use Python 3.11+, Git, an NVIDIA GPU with a compatible serving engine, and an authenticated coding-agent CLI. For a remote GPU, configure the run directory using the [environment template](.env.example).

```bash
git clone https://github.com/ToprakG/pareto-infer.git
cd pareto-infer
python -m pip install -e .
mkdir -p runs/qwen-small && cd runs/qwen-small
pareto-infer init --model Qwen/Qwen2.5-0.5B-Instruct --engine sglang \
  --workload chat-short --concurrency 8
pareto-infer run --agent codex --engine-source --max-experiments 8 --plot
pareto-infer frontier
```

Open `.pareto/reports/progress.html` for the live graph and `.pareto/reports/run-result.json` for the final result. Use `--ttft-p99` and `--itl-p99` at initialization for a latency-constrained workload. SGLang, vLLM and TensorRT-LLM have pinned source adapters. The capture-and-replay workflow shown above targets SGLang Triton decode attention.

### Run the Gemma workload

From the repository root, configure Vast and Hugging Face access in a local `.env`. This command rents a GPU and runs a fresh agent search. The search trajectory can differ from the published run.

```bash
python scripts/benchmark_suite.py --model google/gemma-4-31B-it \
  --engine sglang --engine-source --agent codex --gpu 'RTX PRO 6000 WS' \
  --throughput-only --workload chat-short --concurrency 32 --disk-gb 170 \
  --target-speedup 2 --max-experiments 48 --min-trials 2 \
  --max-hours 3 --max-dph 2 --max-budget 7 --out .pareto/gemma-run
```

## Explore the repository

- [Research workflow and implementation notes](AUTORESEARCH.md)
- [Supervisor and acceptance decisions](src/pareto_infer/supervisor.py)
- [Serving benchmark](src/pareto_infer/evaluation/runner.py) and [decode replay](src/pareto_infer/search/replay.py)
- [Earlier vLLM benchmarks](benchmarks/README.md) on Qwen, Mistral and SmolLM2
- [README figure generator](scripts/plot_gemma.py) · run `python scripts/plot_gemma.py` with Matplotlib installed

Inspired by [Karpathy’s autoresearch](https://github.com/karpathy/autoresearch) and [AutoKernel](https://github.com/RightNow-AI/autokernel). Released under the [MIT license](LICENSE).
