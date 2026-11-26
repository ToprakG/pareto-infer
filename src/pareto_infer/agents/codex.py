"""Let Codex edit a worktree and commit its proposal through the harness."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

from pareto_infer.engines.base import load_engine_config
from pareto_infer.spec import load_goal
from pareto_infer.storage.git_store import GitStore


def main() -> int:
    prompt = Path(sys.argv[1]).read_text()
    prompt += (
        "\nThe harness will create the Git commit after your turn. "
        "Leave your proposed target edits in the current worktree and stop. "
        "In hypothesis.yaml set target to the literal metric name from the prompt, "
        "such as ttft_p99_ms, itl_p99_ms, or goodput_tok_s. "
        "Copy parent_id and the selected stage exactly.\n"
    )
    configuration = load_engine_config(Path.cwd())
    if configuration["engine"] == "sglang" and "Stage: research\n" not in prompt:
        prompt += (
            "For SGLang, available scheduler knobs are max_running_requests, "
            "chunked_prefill_size, and mem_fraction_static. The adapter also supports "
            "attention_backend when the installed version and GPU support it. "
            "Use the goal and previous measurements to pick one change.\n"
        )
    if "GLM-5.3-Flash" in prompt:
        prompt += (
            "This pinned GLM mixed precision profile needs TP2 and its fixed backend and speculative settings. "
            "Limit max_running_requests to at most five because the profile has 28 recurrent state slots. "
            "The benchmark uses four concurrent requests. Try changes that can affect that load.\n"
        )
    result = subprocess.run(["codex", "exec", "--sandbox", "workspace-write", prompt], check=False)
    if result.returncode:
        return result.returncode

    git = GitStore(Path.cwd())
    status = git._run(["status", "--porcelain", "-z", "--no-renames", "--untracked-files=all"])
    paths = [entry[3:] for entry in status.split("\0") if entry]
    if not paths:
        print("Codex did not leave a proposal")
        return 1
    if any(not path.startswith("target/") for path in paths):
        print("Codex edited paths outside target/")
        return 1
    hypothesis_path = Path("target/hypothesis.yaml")
    if hypothesis_path.is_file() and not hypothesis_path.is_symlink() and Path("pareto.yaml").is_file():
        try:
            hypothesis = yaml.safe_load(hypothesis_path.read_text())
        except yaml.YAMLError:
            hypothesis = None
        if isinstance(hypothesis, dict):
            goal = load_goal(Path("pareto.yaml"))
            aliases = {
                objective.key(concurrency): f"{objective.metric} at c={concurrency}"
                for objective in goal.objectives for concurrency in objective.concurrencies
            }
            target = hypothesis.get("target")
            if isinstance(target, str) and target in aliases:
                hypothesis["target"] = aliases[target]
                hypothesis_path.write_text(yaml.safe_dump(hypothesis, sort_keys=False))

    git._run(["add", "--", "target/"])
    git._run(["-c", "core.hooksPath=/dev/null", "commit", "-m", "Propose serving configuration", "--", "target/"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
