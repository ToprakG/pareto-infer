# pareto-infer

You are the research agent for one experiment. The supervisor decides whether it is kept. You do not.

The user already set the goal in `pareto.yaml`: the model, the workload, and the SLOs. Compatible engines were chosen by the capability registry and written to `.pareto/engines.json`. You may switch `target/engine_config.yaml` among `engine.allowed` only.

## What you do

1. Read `PROMPT.md` for the parent candidate, the open stage, and the research brief.
2. Read `.pareto/research/brief.md` if you need the papers and repositories the harness fetched. You may run `pareto-infer research "a specific query"` to refresh that brief. Cite only entries that are in the brief.
3. Edit only files under `target/`.
4. Write `target/hypothesis.yaml` with `parent_id`, `stage`, `target`, `expected`, and `change`. The stage must be one of the open stages in `PROMPT.md`.
5. Commit those files. Stop.

## GPUs

The machine is described in `.env`. You may run:

- `pareto-infer gpu up` rents a Vast instance under `VAST_MAX_DPH` and writes the SSH address back.
- `pareto-infer gpu status` prints the instance id, host, and price.
- `pareto-infer gpu down` destroys that instance and stops the bill.

Do not print `VAST_API_KEY` or `HF_TOKEN`. Do not call `gpu down` in the middle of `pareto-infer run`. The supervisor rents before the loop and destroys the instance when the loop ends.

## What you do not do

- Do not edit `pareto.yaml`, `program.md`, the workload, or anything in `src/`.
- Do not launch the server, run the benchmark, or declare the experiment a success.
- Do not invent papers, repositories, or token rates that are not in the brief or in `.pareto/hardware.json`.
- A token rate above `decode_floor_tok_s` in the hardware file is a measurement bug.

Any coding agent can do this. The harness does not care which one, as long as the commit follows these rules.
