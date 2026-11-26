"""Package the exact command and evidence of a holdout-validated candidate."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import yaml

from pareto_infer.engines.base import ADAPTERS
from pareto_infer.export.validate import holdout_passed
from pareto_infer.spec import load_goal
from pareto_infer.storage.database import Database
from pareto_infer.storage.git_store import GitStore

_IMAGES = {
    "vllm": "vllm/vllm-openai:latest",
    "sglang": "lmsysorg/sglang:latest",
    "trtllm": "nvcr.io/nvidia/tensorrt-llm/release:latest",
}


def write_bundle(root: Path, candidate_id: str, out: Path) -> Path:
    db = Database(root / ".pareto" / "state.db")
    try:
        candidate = next((row for row in db.candidates() if row.id == candidate_id), None)
    finally:
        db.close()
    if candidate is None:
        raise FileNotFoundError(f"No candidate {candidate_id} in the archive")
    if candidate.manifest.get("validation", {}).get("status") == "near_miss":
        raise ValueError(f"{candidate.id} is a search-only candidate and has not met the deployment gates")
    path = root / ".pareto" / "reports" / candidate.id / "holdout.json"
    evidence = json.loads(path.read_text()) if path.is_file() else {}
    goal = load_goal(root / "pareto.yaml")
    if not holdout_passed(evidence, candidate, root, goal):
        raise ValueError(f"{candidate_id} requires passing holdout evidence for its archived commit")
    git = GitStore(root)
    if git.rev_parse(candidate.git_ref) != candidate.commit_sha:
        raise ValueError(f"{candidate.id} ref does not match the archive")
    config = yaml.safe_load(git._run(["show", f"{candidate.commit_sha}:target/engine_config.yaml"]))
    adapter = ADAPTERS[candidate.engine]
    argv = adapter.command(goal.model_id, config, goal.port, goal.gpus)
    argv[0] = "trtllm-serve" if candidate.engine == "trtllm" else "python3"
    argv.extend(["--host", "0.0.0.0"])
    command = " ".join('"$MODEL_PATH"' if word == goal.model_id else shlex.quote(word) for word in argv)
    model = shlex.quote(goal.model_id)
    out.mkdir(parents=True, exist_ok=True)
    pinned = _write_source_build(root, out, candidate, git)
    script = out / "serve.sh"
    source_env = ('export PYTHONPATH="$(cat /opt/pareto/runtime-path)${PYTHONPATH:+:$PYTHONPATH}"\n'
                  if pinned else "")
    script.write_text(f'#!/bin/sh\nset -eu\n{source_env}MODEL_PATH=${{MODEL_PATH:-{model}}}\nexec {command}\n')
    script.chmod(0o755)
    compose = {
        "services": {
            "serve": {
                **({"build": "."} if pinned else {"image": _IMAGES[candidate.engine]}),
                "entrypoint": ["sh", "/bundle/serve.sh"],
                "volumes": ["./serve.sh:/bundle/serve.sh:ro"],
                "ports": [f"{goal.port}:{goal.port}"],
                "deploy": {"resources": {"reservations": {"devices": [{
                    "driver": "nvidia",
                    "device_ids": list(map(str, goal.gpus)),
                    "capabilities": ["gpu"],
                }]}}},
            }
        }
    }
    (out / "docker-compose.yml").write_text(yaml.safe_dump(compose, sort_keys=False))
    (out / "benchmark_report.md").write_text(_report(candidate, evidence))
    (out / "holdout.json").write_text(path.read_text())
    return out


def _write_source_build(root, out, candidate, git) -> bool:
    from pareto_infer.engines.source import _CHECKOUT, source_payload, source_pin

    metadata = root / ".pareto"
    revision = metadata / "engine-source.txt"
    if not revision.is_file():
        return False
    pin = source_pin(candidate.engine)
    if revision.read_text().strip() != pin.revision:
        raise ValueError("source bundle revision does not match the candidate's pinned engine")
    image_file = metadata / "engine-image.txt"
    image = image_file.read_text().strip() if image_file.is_file() else pin.image
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/@-]*", image):
        raise ValueError("invalid source worker image reference")
    patch = ""
    if "target/engine.patch" in git._run(["ls-tree", "-r", "--name-only", candidate.commit_sha]).splitlines():
        patch = git._run(["show", f"{candidate.commit_sha}:target/engine.patch"])
    recipe_file = metadata / "native-build.sh"
    recipe = recipe_file.read_text() if recipe_file.is_file() else ""
    (out / "stage-source.py").write_text(_CHECKOUT.lstrip())
    (out / "source-build.json").write_text(source_payload(candidate.engine, patch=patch, recipe=recipe, runtime=True))
    (out / "Dockerfile").write_text(
        f"FROM {image}\n"
        "COPY stage-source.py source-build.json /opt/pareto/\n"
        "RUN python3 /opt/pareto/stage-source.py /opt/pareto/checkout "
        "< /opt/pareto/source-build.json > /opt/pareto/runtime-path\n"
    )
    return True


def _report(candidate, evidence) -> str:
    lines = [
        f"# {candidate.id}", "",
        f"Engine: {candidate.engine}",
        f"Commit: {candidate.commit_sha}",
        "Holdout: passed", "",
        "| Concurrency | Metric | Baseline mean | Candidate mean |",
        "|---|---|---:|---:|",
    ]
    baseline = evidence["baseline"]["trials"]
    trials = evidence["candidate"]["trials"]
    for conc, metrics in trials[0]["per_concurrency"].items():
        for metric in metrics:
            left = sum(trial["per_concurrency"][conc][metric] for trial in baseline) / len(baseline)
            right = sum(trial["per_concurrency"][conc][metric] for trial in trials) / len(trials)
            lines.append(f"| {conc} | {metric} | {left:.3f} | {right:.3f} |")
    for metric in ("top1", "kl"):
        left = sum(trial["quality"][metric] for trial in baseline) / len(baseline)
        right = sum(trial["quality"][metric] for trial in trials) / len(trials)
        lines.append(f"| All prompts | {metric} | {left:.5f} | {right:.5f} |")
    return "\n".join(lines) + "\n"
