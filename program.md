# pareto-infer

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
