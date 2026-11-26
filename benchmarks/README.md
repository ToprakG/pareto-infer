# Benchmark methodology

The benchmark starts a fresh server for each screen or confirmation. The workload, GPU, model, engine version, and latency limits stay fixed within a run. A fixed-concurrency client streams the target number of output tokens and measures the first content chunk and subsequent inter-chunk intervals. Wi-Fi, SSH routing, and how the serving engine groups tokens into chunks can affect those timings.

The screen uses one timed trial. Confirmation uses three trials and uses the conservative side of the estimated 90% interval to judge the frontier. VRAM is peak sampled device usage. A short open-loop burst runs alongside the evidence collection and is stored separately from the closed-loop objective. The quality check compares greedy tokens and an approximation to top-k KL before load warms the prefix cache.

These published measurements predate the fixed warm-up. Current runs send one untimed request per workload prompt before each timed trial. The chart scales each model's measurements by its own baseline. Screening dots can fail a gate. The line advances only when a result enters the frontier with a better conservative objective. The workloads are synthetic, with repeated prompts, and the results describe the listed setup.

[`results.json`](results.json) contains the trial-level metric aggregates and experiment decisions. Exported summaries exclude prompts, request traces, server logs, rental credentials, and SSH addresses.

## Heavier 7B workload

The initial 7B stress setting used `chat-medium`, 48 concurrent requests, and a 20-second measurement window. Under that setting, both 7B baselines failed to produce a usable timed measurement on the A6000. Qwen served all 48 requests after the timing window. The shorter `chat-short` comparison uses 64 output tokens and concurrency 16. Its results have their own baseline and separate chart panels.
