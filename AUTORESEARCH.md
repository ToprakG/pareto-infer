# pareto-infer

An autonomous inference harness. The user sets the model, the workload, and the SLOs. The harness decides which serving engines can run that model on the GPUs it finds, benchmarks the compatible ones, and writes down why the others were excluded. A research agent the user brings proposes one change at a time inside `target/`. The supervisor is the only component that accepts or rejects an experiment. Accepted configs land in an immutable candidate archive. The active frontier is the feasible, non-dominated subset of that archive.

The autoresearch rules stay: one editable target, a frozen benchmark, one experiment per agent invocation, supervisor-controlled execution, keep or revert. Exploration, measurement, validation, and retention are separate components. The agent never decides that its own experiment succeeded.

Same shape as [karpathy/autoresearch](https://github.com/karpathy/autoresearch) and [RightNow-AI/autokernel](https://github.com/RightNow-AI/autokernel): a sandbox, a fixed bench, an append-only record. The keep rule is different. A point is kept when it meets the user's constraints and no confirmed candidate dominates it.

## Goal

A run is whatever `init` was given. This file does not pick a model, a GPU, or a token rate. Ceilings are computed at `init` from the GPUs present and the weights the user named.

```bash
pareto-infer init \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --workload chat-medium \
  --ttft-p99 200ms \
  --itl-p99 30ms
```

That model is one example of a goal. Another model, a local path, or one GPU is the same command with different flags. The user does not name a serving engine. `--engine vllm` is an optional restriction, not a requirement. Omit it and the registry considers every adapter it knows.

| Input | Effect |
|---|---|
| `--model` | Weights to serve. Pinned under `/dev/shm/pareto-infer/<id>` when RAM can hold the files plus 4 GB. `init` stops when the weights cannot be placed in VRAM across the visible GPUs. |
| `--engine`, repeatable, optional | Restricts the registry to those names. Each one is still checked. An unsupported engine is excluded with a written reason, not launched. |
| `--workload` | A preset or a `.jsonl` path. |
| `--ttft-p99`, `--itl-p99` | Hard constraints at every concurrency the user listed. A miss is `failed_slo`. |
| `--max-vram-gb` | Hard cap. Default is measured VRAM minus 4 GB. |
| Quality | `min_top1_match` 0.985 and `max_kl_div` 0.008 against the baseline logits, unless the user overrides them. A miss is `failed_quality`. |

Presets freeze the prompt shape for the night. EOS is ignored and temperature is 0, so a shorter answer cannot look like a faster engine. A custom jsonl replaces the preset.

| Preset | Prompt tokens | New tokens |
|---|---|---|
| `chat-short` | 128 | 64 |
| `chat-medium` | 512 | 256 |
| `rag-long` | 4096 | 256 |
| `code-gen` | 1024 | 512 |

Concurrencies default to `[1, 8, 32]`. `--concurrency` repeats to replace the list.

When the user sets constraints and does not name objectives, the objective vector is **goodput** at each listed concurrency, maximized. Goodput counts output tokens from requests whose own TTFT and ITL met the caps. When the user sets no latency caps, the objective is output tok/s at each concurrency. An explicit `goal.objectives` list replaces that default. A metric cannot be both a constraint and an objective. `init` rejects that.

## Architecture

```mermaid
flowchart TD
  user[User goal: model, workload, SLOs]
  init[Init: hardware, registry, baseline]
  sup[Supervisor]
  parent[Parent selector]
  agent[Research agent]
  valid[Static validation]
  runner[Experiment runner]
  screen[Screen]
  confirm[Confirmation]
  frontier[Frontier manager]
  archive[Candidate archive]
  export[Export and holdout]

  user --> init --> sup
  sup --> parent --> agent --> valid --> runner --> screen
  screen -->|reject| sup
  screen -->|promising| confirm --> frontier
  frontier -->|keep| archive
  frontier -->|discard or uncertain| sup
  archive --> export
```

The supervisor owns lifecycle, budgets, recovery, and the accept decision. The parent selector only chooses which archived candidate to mutate. The agent only writes `target/`. The runner only launches and measures. The frontier manager only judges feasibility, dominance, and uncertainty. None of those three share a writable store. The artifact store is append-only.

| Component | Responsibility | May modify |
|---|---|---|
| CLI / init | Resolve model, hardware, constraints, baseline | The run specification |
| Supervisor | Lifecycle, budgets, recovery, scheduling | Experiment state |
| Parent selector | Pick a frontier candidate to improve | Nothing |
| Research agent | One hypothesis, one commit | `target/` only |
| Experiment runner | Launch the engine, collect measurements | Temporary runtime files |
| Quality gate | Output and numerical correctness | Nothing |
| Benchmark | Throughput, latency, goodput, VRAM | Measurement files |
| Frontier manager | Feasibility, dominance, uncertainty | Frontier state |
| Artifact store | Code, manifest, evidence | Immutable candidate records |
| Exporter | Revalidate and package one candidate | The deployment bundle |

## Repository

```text
pareto-infer/
  pyproject.toml
  AUTORESEARCH.md
  pareto.yaml
  program.md
  src/pareto_infer/
    cli.py
    prepare.py
    supervisor.py
    state.py
    agents/
      command.py
    research/
      sources.py
    search/
      parent_selector.py
      hypothesis.py
      strategy.py
      profiler.py
    engines/
      base.py
      registry.py
      vllm.py
      sglang.py
      trtllm.py
    evaluation/
      runner.py
      correctness.py
      benchmark.py
      statistics.py
      holdout.py
    frontier/
      feasibility.py
      dominance.py
      hypervolume.py
      archive.py
    storage/
      database.py
      git_store.py
      artifacts.py
    export/
      bundle.py
      validate.py
  target/
    engine_config.yaml
    plugin.py
    kernel_configs/
  presets/
    chat-short.json
    chat-medium.json
    rag-long.json
    code-gen.json
  tests/
    test_frontier.py
    test_feasibility.py
    test_runner.py
    test_recovery.py
  .pareto/
    state.db
    hardware.json
    baseline/
    workloads/
    experiments/
    candidates/
    reports/
```

SQLite in WAL mode is the experiment database. `results.tsv` is a human-readable export of that database, rewritten by `status` and at the end of each experiment. It is not the source of truth.

`.pareto/state.db` holds experiments, measurements, candidates, and the supervisor cursor. `.pareto/candidates/<id>/` holds the manifest and the raw benchmark files. The code for a candidate lives at a Git ref, not only as a checkout.

## What init writes

1. `pareto.yaml` and `program.md` from the flags.
2. `.pareto/hardware.json`: GPU names, count, compute capability, VRAM, NVLink, sheet bandwidth, measured copy bandwidth. Decode floor at batch 1 is streamed weight bytes divided by measured bandwidth. Streamed bytes are parameter count times dtype width, excluding the input embedding. The ceiling at the largest concurrency assumes one shared weight read plus KV for this workload. Both numbers are in the hardware file. A tok/s above the ceiling is a bench bug.
3. Tensor parallel. Default 1. If the weights do not fit on one GPU with KV room, `init` raises TP across the visible GPUs until they fit. `--tp` overrides. The agent may change TP inside that GPU count.
4. A weight pin when `/dev/shm` has room.
5. `target/` for the baseline engine: conservative args, no-op `plugin.py`.
6. `.pareto/workloads/workload.jsonl`, frozen for the night.
7. The baseline boot, greedy logprobs for the first 32 prompts under `.pareto/baseline/`, and candidate `candidate-0000` at `refs/pareto/candidate-0000`. If the baseline misses a constraint it is still archived, with `feasible: false`, so later experiments have a parent. It is not on the active frontier.

`init` will not overwrite `.pareto/state.db` without `--force`.

```yaml
model:
  id: meta-llama/Llama-3.3-70B-Instruct
  dtype: bfloat16
  pin_to_shm: true
  tensor_parallel: 4

engine:
  selection: auto            # registry fills baseline and allowed
  include: []                # optional restriction; empty means every known adapter
  baseline: vllm             # written by init, not by the user
  allowed: [vllm, sglang]
  port: 8000
  gpus: [0, 1, 2, 3]

workload:
  preset: chat-medium
  concurrencies: [1, 8, 32]

goal:
  constraints:
    ttft_p99_ms: 200
    itl_p99_ms: 30
    max_vram_gb: 76
    min_top1_match: 0.985
    max_kl_div: 0.008
  objectives:
    - metric: goodput_tok_s
      concurrencies: [1, 8, 32]
      direction: max

search_space:
  tune_cli_flags: true
  tune_kernel_configs: true
  write_custom_kernels: true
  allow_quantization: false
  allow_speculative: false

agent:
  command: null              # optional. "claude -p {prompt}", or empty to wait for your own agent
  step_timeout_sec: 300
  max_hours: 8
```

The agent may not edit `pareto.yaml`. Flags the bench owns are rejected before boot: model path, port, temperature, max tokens, and any quantization or speculative switch the user left off.

## Engine selection

`engine.selection` is `auto`. `init` reads the model `config.json` (architecture, dtype, quantization) and the GPUs (compute capability, VRAM). For each registered engine it answers whether that combination can launch, and it writes the reason when the answer is no.

A compatible engine is one that satisfies all of these:

- The GPU compute capability meets the engine's minimum. FP8 weights also need the engine's FP8 minimum (Ada or newer for the current adapters).
- The quantization method is one the engine serves.
- The architecture is either a general Transformers load (vLLM, SGLang) or a first-party builder the engine lists (TensorRT-LLM). An unreadable architecture excludes TensorRT-LLM and leaves a note on the others.
- The package or launcher can be probed. A missing install stays in the compatible set and is not benchmarked. The report says the package is absent.

`init` writes `.pareto/engines.json` with one verdict per engine. The baseline is the compatible engine with the best capability fit for the workload. A missing package stays eligible and is marked not installed. Init does not boot a server before the weights are local. The first screen of an engine is its smoke, and that goodput is what a later ranking can use. `engine.allowed` is every compatible engine. The agent may switch inside that list. An engine that was excluded cannot be selected later by editing `target/`. `--engine` on the command line only narrows the list before the check.

No CUDA device means every engine is excluded and `init` stops with those reasons. It does not invent a baseline.

## GPUs

`.env` in the directory you launch from says where the GPUs are. Copy `.env.example`. `PARETO_GPU_PROVIDER` is `local`, `ssh`, `vast`, `nebius`, or `runpod`.

`local` runs `nvidia-smi` on this machine. `ssh` uses a box you can already reach. Nebius and RunPod are looked up by instance id and are not created from here.

Vast is rented and destroyed from this file:

- `pareto-infer gpu up` searches verified on-demand offers for `VAST_GPU_NAME` (default `RTX 4090`, `VAST_NUM_GPUS` of them) and accepts the cheapest one at or under `VAST_MAX_DPH`. It refuses to rent if that cap is empty. The image is `VAST_IMAGE` (default `vllm/vllm-openai:latest`) with `VAST_DISK_GB`. `HF_TOKEN` is placed in the instance environment and in a root-only file on the box. It is not printed and it is not put on a command line.
- `pareto-infer gpu down` deletes that instance. Deletion stops the bill and drops the disk.
- `pareto-infer init` on `vast` rents first when no instance is attached, because engine selection needs the real GPU.
- `pareto-infer run` attaches to the instance, caches the model on it, runs the loop, and destroys the instance on the way out when this process created it. `PARETO_GPU_DESTROY=never` leaves it up. `always` also destroys an instance you had already rented. `--keep-gpu` is the same as `never` for that process. A run with no agent command does not rent a new instance.

The public half of `PARETO_SSH_KEY` is registered on the Vast account so this machine can log in. The engine process is started over SSH. With `PARETO_API_BASE` empty, the bench opens a tunnel and still talks to `127.0.0.1` on the port in `pareto.yaml`. The remote command uses `python3` on the instance, not the Python on your laptop. `CUDA_VISIBLE_DEVICES` is the device list the engine process sees.

## Research, and the agent you bring

The harness does not ship a coding agent. `program.md` is the contract. Two ways to satisfy it:

- `pareto-infer run` with no agent command prepares a worktree and `PROMPT.md`, then waits. Open the directory in Claude, Codex, or any other agent and tell it to read `program.md`.
- `pareto-infer run --agent claude` or `--agent-cmd 'claude -p {prompt}'` is a preset for a command you already installed. `{prompt}` is the prompt file. `codex` and `opencode` are the same kind of preset. An unknown binary fails the experiment and does not touch a candidate ref.

Before the prompt is written, the supervisor fetches a research brief into `.pareto/research/brief.md`: recent arXiv papers and GitHub repositories for the model architecture, the baseline engine, and the binding constraint. Kernel stage queries add Triton. A failed lookup is written into the brief as a failure. The agent is told to cite only entries that are in the brief. `pareto-infer research "flashinfer decode"` refreshes it on demand.

## Experiment lifecycle

Each experiment is a row in SQLite with one state. A crash mid-state resumes or is marked failed. It is never promoted to kept.

```mermaid
stateDiagram-v2
  [*] --> PLANNED
  PLANNED --> EDITING
  EDITING --> COMMITTED
  COMMITTED --> VALIDATING
  VALIDATING --> SMOKE_TEST
  SMOKE_TEST --> SCREENING
  SCREENING --> CONFIRMING
  SCREENING --> DISCARDED
  SCREENING --> FAILED
  CONFIRMING --> KEPT
  CONFIRMING --> UNCERTAIN
  CONFIRMING --> DISCARDED
  CONFIRMING --> FAILED
  KEPT --> ARCHIVED
  UNCERTAIN --> ARCHIVED
  DISCARDED --> ARCHIVED
  FAILED --> ARCHIVED
```

1. The parent selector chooses a candidate. With an empty feasible frontier the parent is the baseline.
2. The supervisor adds a Git worktree at that commit under `.pareto/worktrees/<experiment_id>/`. The agent's edits happen there. The candidate refs are not moved.
3. The agent is invoked with the goal, the hardware file, the frontier summary, recent outcomes, and any profiler evidence. It must leave one structured hypothesis and one commit that touches only `target/`.
4. Static validation checks the engine is allowed, the search-space flags permit the diff, the plugin imports, and the schema is legal. A foul commit is `FAILED` and the worktree is deleted. The parent ref stays.
5. The runner boots the server in a new session, runs the quality gate, then the screen.
6. A screen that is clearly dominated or infeasible stops. A screen that might join or reshape the frontier goes to confirmation.
7. Confirmation uses repeated trials and a conservative bound. Feasible and non-dominated becomes `KEPT` and gets `refs/pareto/<candidate_id>`. A bound that crosses a constraint or a neighbor becomes `UNCERTAIN`. Dominated becomes `DISCARDED`.
8. The worktree is removed, the process group is killed, and the supervisor waits until that experiment's GPU memory is gone. Then it writes the row and loops.

`KEPT` and `UNCERTAIN` both copy their manifest into `.pareto/candidates/`. Only `KEPT` can sit on the active frontier. `UNCERTAIN` can be selected later for more confirmation. A discard deletes the worktree and leaves every existing ref in place.

Ctrl+C, the agent timeout, and the bench timeout share one cleanup: SIGTERM the process group, SIGKILL after 5 seconds, wait until `nvidia-smi` shows that group's memory is gone. On the next `run`, any row still in `EDITING`, `SCREENING`, or `CONFIRMING` is marked `FAILED` with reason `interrupted`, or re-queued from the last durable state if the commit and manifest are intact. An interrupted row is not a keep.

## Evaluation

Three tiers. Cost stays on the early one.

**Screen, every experiment.** Schema, boot, smoke correctness on a handful of prompts, one 20 second closed loop per concurrency. Reject obvious SLO misses, crashes, and points dominated by the conservative frontier by more than the noise margin.

**Confirmation, promising screens.** Three trials. Mix closed-loop concurrency with a short open-loop burst at the same rates. Record per-request TTFT, ITL, token counts, and VRAM, not only the aggregates. Feasibility uses the conservative side of a 90% interval: the upper bound for latency and VRAM, the lower bound for goodput and top-1, the upper bound for KL. A point is feasible only when every conservative bound sits inside the user's constraints. Dominance compares those same conservative objective values. The noise margin is 1.5% of the baseline value on that objective. A candidate whose interval still crosses a constraint or a neighbor is `UNCERTAIN`, not kept.

**Holdout, before export and on `validate`.** Prompts the night did not train on, mixed lengths, a longer run, and a wider behavioral check than the 32-prompt logit gate. Export refuses a candidate that has not passed holdout.

The frontier stores the conservative estimates. The best trial is evidence in the manifest. It is not the number that grants membership.

Bench kill for a screen is 90 seconds plus 30 seconds per concurrency, times tensor parallel when TP is greater than 1. Confirmation is allowed three times that. A hang is `FAILED`.

## Archive and frontier

The candidate archive is every immutable confirmed or uncertain candidate: code, config, runtime manifest, raw measurements. The active frontier is the subset that is feasible and not dominated.

A candidate leaves the frontier when a later one dominates it. Its ref, manifest, and evidence stay. Historical value is the archive. Deployability is the frontier.

```yaml
candidate_id: candidate-0019
parent_id: candidate-0012
git_ref: refs/pareto/candidate-0019
commit: <sha>
configuration:
  engine: vllm
  tensor_parallel: 4
measurements:
  c1: { goodput_tok_s: 520 }
  c8: { goodput_tok_s: 1540 }
  c32: { goodput_tok_s: 2200 }
validation:
  quality_passed: true
  constraints_passed: true
  confirmation_runs: 3
  estimate: conservative_90
status: frontier   # frontier | archived | uncertain
```

Those measurement numbers are a schema illustration, not a result from a run.

Hypervolume, against a nadir taken from the baseline, is a summary on `status`. It is not the reward the parent selector maximizes, and it is not how `export` picks a default. Export takes `--candidate`.

## Search policy

The supervisor opens and closes optimization families. The agent does not upgrade its own permissions. Stages are re-entered. They are not a one-way ladder.

| Stage | What the agent may change | When the supervisor opens it |
|---|---|---|
| 1. Runtime | Engine inside `allowed`, TP, scheduler, memory, batching, CUDA graphs, attention backend | From the first experiment, if `tune_cli_flags` is on |
| 2. Local | The same flags, aimed at a binding constraint or a thin part of the frontier | After a feasible point exists, or after three SLO misses name the same constraint |
| 3. Kernels | `kernel_configs/` and `plugin.py` | After a profile of the current parent exists, and the matching search flag is on |
| 4. Refinement | Small edits, plus extra confirmation of `UNCERTAIN` rows | When the frontier has at least two points, or uncertainty is the reason a point is stuck |

Parent choice, in order, skipping anyone who already has three failed children in a row on the same stage:

1. An `UNCERTAIN` candidate whose interval is widest.
2. The feasible point with the fewest children on the objective that has been improved least.
3. The feasible point closest to a binding constraint.
4. The baseline, when nothing feasible exists.

The hypothesis the agent must commit beside the diff:

```yaml
parent_id: candidate-0012
stage: runtime
target: itl_p99 at c=32
expected: "lower tail by shrinking chunked prefill"
change: "chunked_prefill_size 8192 -> 2048"
```

The supervisor rejects a hypothesis whose stage is closed, whose target is not in the goal, or whose diff touches a disabled layer.

After three failures, the supervisor profiles the parent and leaves `.pareto/experiments/<id>/profile.txt` for the next call. Profiling is not part of every screen.

## CLI

```bash
pareto-infer init \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --workload chat-medium \
  --ttft-p99 200ms \
  --itl-p99 30ms

pareto-infer run --max-hours 8
pareto-infer run --agent-cmd 'claude -p {prompt}' --max-hours 8

pareto-infer research "vllm chunked prefill"

pareto-infer status
pareto-infer frontier
pareto-infer history

pareto-infer validate --candidate candidate-0019

pareto-infer export --candidate candidate-0019 --out ./prod-deploy/
```

`run` with no agent command waits in this directory for the commit your own agent makes. `--agent claude`, `--agent codex`, and `--agent opencode` only expand to a command line. `research` writes the brief the next prompt will include.

`status` prints the goal, frontier size, conservative goodput at each concurrency, failure counts, and the binding constraint. `frontier` prints the active set. `history` prints experiments in order with state, parent, and status. `validate` runs holdout on one archived candidate and does not move the frontier. `export` runs holdout if it is missing, then writes a bundle that does not import the harness:

| Path | Contents |
|---|---|
| `serve.sh` | Engine, args, TP, environment. `MODEL_PATH` is the user's model id, not the `/dev/shm` pin. |
| `docker-compose.yml` | One service, the user's port, the GPUs this candidate used. |
| `custom_ops/` | Present when `plugin.py` is more than a no-op. |
| `kernel_configs/` | Present when that layer was used. |
| `benchmark_report.md` | Baseline versus this candidate. TTFT, ITL, goodput, VRAM, top-1, KL, pass or fail against the user's constraints, including holdout. |

`--max-hours` stops the supervisor from planning a new experiment. The in-flight experiment still reaches a terminal state or `FAILED` / `interrupted`.

## Invariants

Tests in `tests/` lock these. A change that breaks one is a failed milestone.

1. The agent can edit only `target/`.
2. The agent cannot modify the goal, the workload, the measurement code, or the accept decision.
3. Every experiment has an immutable id, a parent id, a commit, and a runtime manifest.
4. Every retained candidate has a durable `refs/pareto/<id>` ref.
5. Feasibility is decided before Pareto membership.
6. An `UNCERTAIN` candidate cannot be written onto the frontier.
7. Raw per-request records are stored next to every aggregate.
8. Every experiment owns its server process group and its cleanup.
9. A crash or an interrupt cannot delete a candidate ref or rewrite another candidate's manifest.
10. `export` names one candidate and refuses one that has not passed holdout.

## Milestones

| Milestone | Deliverable |
|---|---|
| M1. Reliable core | CLI, one engine adapter, supervisor, SQLite, Git candidate refs, baseline, closed-loop screen. The adapter interface exists for the other engines. |
| M2. Trustworthy frontier | Quality gate, repeated trials, conservative feasibility, archive versus frontier, crash recovery. |
| M3. Autonomous research | Agent adapters, structured hypotheses, parent selection, profiling, staged search. |
| M4. Production validation | Open-loop load, holdout workloads, broader correctness, `validate` and `export`. |

M1 is the registry, the vLLM launcher, the supervisor, SQLite, and candidate refs. SGLang and TensorRT-LLM are the same adapter interface and the same capability check. An engine that fails the check is listed in `.pareto/engines.json` with the reason, and it is not a parent the agent can choose.

## Current implementation

A confirmed near-miss can remain in the search when it reduces a parent's p99 latency violation without materially increasing another violation or lowering raw throughput. Quality and VRAM remain hard gates. The supervisor prefers eligible feasible parents, then eligible near-misses, then uncertain candidates or the baseline. Near-misses cannot be exported. Each timed trial has one untimed pass through the workload prompts at the trial's concurrency. Start a fresh run when upgrading an archive from the earlier timing protocol.


The supervisor measures the archived baseline before the first proposal. Initialization prepares the run and baseline commit so that evaluation can happen on the GPU used for the run. Opening a worktree is the same for manual and command agents. The supervisor validates the proposal against the selected parent and stage before launching a server, then stores raw requests, quality results, and the conservative objective vector. An older archive that predates these measurements keeps its refs and evidence. Its previous measurements are retired from the active frontier when the new baseline is recorded.

Streaming latency is measured at client-visible content chunks. Servers can combine multiple tokens in a chunk, which limits ITL precision. The runner probes quality once per fresh server before performance traffic warms the prefix cache. Open-loop bursts provide separate evidence during confirmation and holdout. Closed-loop trials supply the latency and goodput used for frontier membership. VRAM is sampled as the largest used memory across selected GPUs, including any unrelated allocations on those devices.

Kernel search requires engine-side plugin and kernel-config loading plus a profile of the selected parent. The current profiler captures a device snapshot and leaves the kernel stage closed. Agent commit checks enforce the acceptance contract on the proposed change. Agents still run with the permissions of the supplied command or external editor, so use a trusted agent or impose process isolation separately.

GPU copy-bandwidth and NVLink measurements, tokenized preset lengths, model pinning, and remote server cleanup after a hard supervisor crash remain outside the verified workflow. The launchers and container bundles still need an end-to-end smoke test on each supported GPU backend.

## Small-GPU smoke run

```bash
bash scripts/smoke_run.sh --check
bash scripts/smoke_run.sh --run
bash scripts/smoke_run.sh --run --agent codex
pareto-infer plot
```

The smoke runner starts a fresh run on one Vast RTX 3060, with a default offer cap of $0.12/hour. It serves Qwen2.5-0.5B-Instruct through vLLM at concurrency 8 and tries three scheduler proposals. The smoke script pins vLLM v0.8.3 and filters for compatible hosts. You can override the image with VAST_IMAGE and the host CUDA floor with VAST_MIN_CUDA. The supervisor checks the hourly rate again after provisioning and releases any rental above the cap. The built-in smoke agent tries a fixed set of settings. Pass `--agent codex` or `--agent claude` to have an LLM propose those changes. The run prints the installed engine version, releases its GPU at exit, and writes the graph in the run directory under `.pareto/reports/progress.html`. Queue time, image pulls, and the last experiment can extend wall-clock time beyond the experiment planning window.

The vLLM container name includes `openai` because it implements the OpenAI-compatible HTTP API. The model weights come from Hugging Face and inference runs on the GPU host. The optional research agent has its own provider and authentication. For engine comparisons, use images with the relevant engines installed and run each version against the same workload and hardware. A single run should keep the engine image version fixed.

### Measuring a serving change

Remote runs execute warm-up and timed traffic on the GPU host over loopback. Each screen records the offered arrival time and frozen prompt index for every request. When confirmation is uncertain and the remaining time permits two screens, the supervisor repeats the unchanged parent and the candidate on that arrival trace. The two measurements appear under the experiment as `parent-repeat.json` and `candidate-repeat.json`. They inform later experiments. Frontier admission still uses the quality checks and full confirmation.

Pinned SGLang baselines and confirmations collect an unscored profile after the timed windows. The next proposal receives its selected parent's kernel timings, annotated scheduler steps when available, and queue-depth samples from the engine log.

For Triton decode edits, write the cumulative source diff to `target/engine.patch` in the proposal worktree. Run the `pareto-infer replay` command printed in the experiment prompt to time multiple edits on the attached GPU. The first call for each parent starts an unscored eager-decode server to capture argument shapes, strides, dtypes, page size, and active KV indices. Subsequent replays reuse the fixture without starting the server. Replay regenerates floating-point inputs with a fixed seed, checks candidate output against the parent, and reports median GPU milliseconds for each captured case. Serving confirmation includes the parent configuration's normal CUDA graph settings. The supervisor also runs this comparison automatically for patches touching `decode_attention.py`. Set `replay: false` in the hypothesis to skip that comparison.
