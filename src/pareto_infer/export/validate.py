"""Compare an archived commit with the baseline on frozen holdout prompts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from pareto_infer.frontier.dominance import judge_confirmation
from pareto_infer.storage.git_store import GitStore


def evaluation_digest(root, goal, *, holdout=False):
    frozen = replace(goal, agent_command=None, max_hours=0, step_timeout_sec=0)
    digest = hashlib.sha256(json.dumps(asdict(frozen), sort_keys=True).encode())
    workload = "holdout.jsonl" if holdout else "workload.jsonl"
    digest.update(b"gpu-host-stream-window-v3-40s-holdout60s")
    digest.update((root / ".pareto" / "workloads" / workload).read_bytes())
    filenames = ["native-build.sh"]
    if holdout:
        filenames.extend(["engine-source.txt", "engine-image.txt"])
    for name in filenames:
        path = root / ".pareto" / name
        if path.is_file():
            digest.update(name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def holdout_passed(evidence, candidate, root, goal):
    return (
        evidence.get("passed") is True
        and evidence.get("commit") == candidate.commit_sha
        and evidence.get("evaluation_digest") == evaluation_digest(root, goal, holdout=True)
    )


def validate_candidate(root, goal, db, runner, candidate_id: str) -> bool:
    candidates = {candidate.id: candidate for candidate in db.candidates()}
    if candidate_id not in candidates:
        raise ValueError(f"no such candidate {candidate_id}")
    candidate = candidates[candidate_id]
    baseline = candidates["candidate-0000"]
    git = GitStore(root)

    def evaluate(candidate, measure):
        if git.rev_parse(candidate.git_ref) != candidate.commit_sha:
            raise ValueError(f"candidate ref does not match the archive: {candidate.id}")
        with TemporaryDirectory(prefix="pareto-holdout-") as directory:
            work = Path(directory) / "checkout"
            git.worktree_add(work, candidate.commit_sha)
            try:
                return measure(work, goal)
            finally:
                git.worktree_remove(work)

    reference = evaluate(baseline, lambda work, goal: runner.baseline(work, goal, holdout=True))
    measured = evaluate(candidate, runner.holdout) if reference.status == "measured" else reference
    passed = False
    if measured.status == "measured":
        quality_ok = all(trial.quality and trial.quality.ok for trial in measured.trials)
        decision = judge_confirmation(
            trials=[trial.per_concurrency for trial in measured.trials],
            goal=goal,
            frontier=[],
            scales=[],
            quality_ok=quality_ok,
            quality_reason="holdout quality gate failed",
            quality_samples=[trial.quality for trial in measured.trials],
        )
        passed = decision.status == "kept"
    path = root / ".pareto" / "reports" / candidate_id / "holdout.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "commit": candidate.commit_sha,
        "evaluation_digest": evaluation_digest(root, goal, holdout=True),
        "passed": passed,
        "baseline": asdict(reference),
        "candidate": asdict(measured),
    }, indent=2) + "\n")
    return passed
