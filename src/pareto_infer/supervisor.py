"""One experiment. The agent proposes. This module accepts or rejects."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shlex
import shutil
import sys
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from pareto_infer.engines.base import ADAPTERS
from pareto_infer.export.validate import evaluation_digest
from pareto_infer.frontier.dominance import (
    advances_search,
    dominates,
    hypervolume,
    judge_confirmation,
    nadir_from_baseline,
    screen_is_promising,
    search_metrics,
    to_maximization,
    within_noise,
)
from pareto_infer.research.sources import build_brief, queries_for
from pareto_infer.search.hypothesis import load_hypothesis, validate_hypothesis
from pareto_infer.search.parent_selector import select_parent
from pareto_infer.search.profiler import capture
from pareto_infer.search.strategy import binding_constraint, choose_stage, open_stages
from pareto_infer.state import ExperimentState
from pareto_infer.storage.database import CandidateRow, Database
from pareto_infer.storage.git_store import GitStore


DENY_ALWAYS = {"model", "model_path", "port", "temperature", "max_tokens", "max_new_tokens"}


class Supervisor:
    def __init__(self, root: Path, goal, db: Database, git: GitStore, runner, agent=None, research=None,
                 idea_check=None, target_speedup=None):
        self.root = root
        self.goal = goal
        self.db = db
        self.git = git
        self.runner = runner
        self.agent = agent
        self.research = research or build_brief
        self.frozen_inputs = self._input_digests()
        self.source_checkout = getattr(runner, "source_checkout", None)
        self.idea_check = idea_check
        self.target_speedup = target_speedup
        self.screen_seconds = 0.0
        self.confirm_seconds = 0.0

    def _input_digests(self):
        paths = [
            self.root / "pareto.yaml",
            self.root / ".pareto" / "workloads" / "workload.jsonl",
            self.root / ".pareto" / "workloads" / "holdout.jsonl",
        ]
        paths.extend(path for name in ("engine-source.txt", "engine-image.txt", "native-build.sh")
                     if (path := self.root / ".pareto" / name).is_file())
        return {path: hashlib.sha256(path.read_bytes()).digest() for path in paths}

    def recover(self) -> list[str]:
        marked = []
        for exp in self.db.unfinished():
            self.db.set_state(
                exp.id,
                ExperimentState.FAILED,
                status="failed",
                error="interrupted before a terminal state",
            )
            self.db.set_state(exp.id, ExperimentState.ARCHIVED, status="failed", error="interrupted")
            self._cleanup(exp.id)
            marked.append(exp.id)
        return marked

    def ensure_baseline(self) -> float | None:
        baseline = next(candidate for candidate in self.db.candidates() if candidate.id == "candidate-0000")
        path = self.root / ".pareto" / "baseline"
        digest = evaluation_digest(self.root, self.goal)
        stored_digest = baseline.manifest.get("evaluation_digest")
        if stored_digest and stored_digest != digest:
            raise RuntimeError("the goal, workload, or benchmark protocol changed; initialize a fresh run")
        if baseline.vector and stored_digest == digest and (path / "logits-v2.json").is_file() and (path / "measurement.json").is_file():
            return baseline.manifest.get("measurement_seconds")
        with TemporaryDirectory(prefix="pareto-baseline-") as directory:
            work = Path(directory) / "checkout"
            self.git.worktree_add(work, baseline.commit_sha)
            try:
                started = time.monotonic()
                measured = self.runner.baseline(work, self.goal)
                elapsed = measured.measurement_seconds or (time.monotonic() - started)
                configuration = _config(work)
            finally:
                self.git.worktree_remove(work)
        path.mkdir(parents=True, exist_ok=True)
        (path / "measurement.json").write_text(json.dumps(asdict(measured), indent=2) + "\n")
        if measured.status != "measured":
            raise RuntimeError(f"baseline measurement failed: {measured.error}")
        decision = judge_confirmation(
            trials=[trial.per_concurrency for trial in measured.trials],
            goal=self.goal,
            frontier=[],
            scales=[],
            quality_ok=True,
            quality_reason="",
            quality_samples=[trial.quality for trial in measured.trials],
        )
        self.db.record_baseline(decision.vector, decision.status == "kept", {
            "configuration": configuration,
            "search_metrics": decision.search_metrics,
            "evaluation_digest": digest,
            "measurement_seconds": elapsed,
            "commit": baseline.commit_sha,
            "validation": {"status": decision.status, "reason": decision.reason, "slack": decision.slack},
        })
        return elapsed

    def step(self) -> str:
        candidates = self.db.candidates()
        experiments = list(reversed(self.db.recent_experiments(100)))
        binding, misses = binding_constraint(self.db.recent_experiments(15))
        feasible = any(cand.status == "frontier" for cand in candidates)
        frontier = [cand for cand in candidates if cand.status == "frontier"]
        uncertain = any(cand.status == "uncertain" for cand in candidates)
        profile_path = self.root / ".pareto" / "profile.txt"
        stages = open_stages(
            self.goal.search,
            feasible_exists=feasible,
            frontier_size=len(frontier),
            uncertain_exists=uncertain,
            same_constraint_misses=misses,
            has_profile=False,
        )
        if self.source_checkout:
            stages = {"research"}
        stage = choose_stage(stages, self.db.recent_experiments(10))
        parent = (next(iter(frontier)) if self.source_checkout and len(frontier) == 1
                  else select_parent(candidates, experiments, stage))
        exp_id = self.db.create_experiment(parent.id, stage)
        work = self.root / ".pareto" / "worktrees" / exp_id
        waiting = False
        try:
            self.db.set_state(exp_id, ExperimentState.EDITING)
            if stage not in stages:
                raise ValueError("no optimization stages are open")
            self.git.worktree_add(work, parent.commit_sha)
            if misses >= 3 and not profile_path.exists():
                capture(profile_path)
            brief = "" if self.source_checkout else self._research(parent.engine, binding, stage)
            prompt_path = self._write_prompt(exp_id, work, parent, stage, stages, brief, binding)
            if self.agent is None:
                waiting = True
                self.db.set_state(exp_id, ExperimentState.EDITING, error="waiting for an external agent commit")
                (self.root / ".pareto" / "WAITING").write_text(exp_id + "\n")
                return exp_id
            result = self.agent.run(prompt_path, work, self.goal.step_timeout_sec)
            if result is not None and not result.ok:
                self._fail(exp_id, "failed", result.output or "agent command failed")
                return exp_id
            return self._evaluate_commit(exp_id, work, parent, stage)
        except subprocess.TimeoutExpired:
            self._fail(exp_id, "failed", "agent timed out")
            return exp_id
        except (Exception, KeyboardInterrupt) as exc:
            self._fail(exp_id, "failed", str(exc) or "interrupted")
            raise
        finally:
            if not waiting:
                self._cleanup(exp_id)
            self.db.export_tsv(self.root / "results.tsv")

    def resume_after_commit(self, exp_id: str) -> str:
        row = next(exp for exp in self.db.unfinished() if exp.id == exp_id)
        parent = next(cand for cand in self.db.candidates() if cand.id == row.parent_id)
        work = self.root / ".pareto" / "worktrees" / exp_id
        try:
            return self._evaluate_commit(exp_id, work, parent, row.stage)
        except (Exception, KeyboardInterrupt) as exc:
            self._fail(exp_id, "failed", str(exc) or "interrupted")
            raise
        finally:
            self._cleanup(exp_id)
            self.db.export_tsv(self.root / "results.tsv")

    def _cleanup(self, exp_id: str) -> None:
        self.git.worktree_remove(self.root / ".pareto" / "worktrees" / exp_id)
        marker = self.root / ".pareto" / "WAITING"
        if marker.exists() and marker.read_text().strip() == exp_id:
            marker.unlink()

    def expire(self, exp_id: str) -> None:
        self._fail(exp_id, "failed", "timed out waiting for an agent commit")
        self._cleanup(exp_id)
        self.db.export_tsv(self.root / "results.tsv")

    def _evaluate_commit(self, exp_id, work, parent, stage):
        sha = _head(work)
        if sha == parent.commit_sha:
            self._fail(exp_id, "failed", "agent produced no commit")
            return exp_id
        frontier = self.db.candidates("frontier")
        self.db.set_state(exp_id, ExperimentState.COMMITTED, commit_sha=sha, error="")
        self.db.set_state(exp_id, ExperimentState.VALIDATING)
        try:
            if self._input_digests() != self.frozen_inputs:
                raise ValueError("the frozen goal or workload changed during the run")
            self._validate_tree(work, parent.commit_sha, sha, stage)
            hypothesis = load_hypothesis(work)
            validate_hypothesis(hypothesis, parent_id=parent.id, open_stage_names={stage})
            self._validate_target(hypothesis.target)
        except (ValueError, OSError, SyntaxError, yaml.YAMLError) as exc:
            self._fail(exp_id, "foul", str(exc))
            return exp_id
        self.db.set_state(exp_id, ExperimentState.SMOKE_TEST, hypothesis=hypothesis.as_dict(), engine=_engine(work))
        if stage == "research" and not self._screen_idea(exp_id, work):
            return exp_id
        patch = work / "target/engine.patch"
        if stage == "research" and patch.exists() and _engine(work) == "sglang" and hasattr(self.runner, "_evaluate"):
            proposal = yaml.safe_load((work / "target/hypothesis.yaml").read_text())
            if proposal.get("replay", True) and "decode_attention.py" in patch.read_text():
                from pareto_infer.search.replay import replay
                parent_dir = (self.root / ".pareto/experiments" / parent.experiment_id
                              if parent.experiment_id else self.root / ".pareto/baseline")
                with TemporaryDirectory(prefix="pareto-replay-parent-") as directory:
                    control = Path(directory) / "parent"
                    self.git.worktree_add(control, parent.commit_sha)
                    try:
                        report = replay(self.runner, self.goal, control, work, parent_dir)
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        report = {"status": "unavailable", "reason": str(exc)}
                    finally:
                        self.git.worktree_remove(control)
                (self.root / ".pareto/experiments" / exp_id / "decode-replay.json").write_text(json.dumps(report))
        self.db.set_state(exp_id, ExperimentState.SCREENING)
        started = time.monotonic()
        screen = self.runner.screen(work, self.goal)
        if screen.status == "measured":
            self.screen_seconds = max(self.screen_seconds, time.monotonic() - started)
        self._store(exp_id, "screen", screen)
        if screen.status != "measured":
            self._fail(exp_id, screen.status, screen.error)
            return exp_id
        point = screen.trials[0].per_concurrency
        scales = self._scales()
        promising, why = screen_is_promising(point, self.goal, self._frontier_vectors(frontier), scales)
        parent_metrics = parent.manifest.get("search_metrics", [])
        potential_progress = (
            bool(parent_metrics)
            and not parent.feasible
            and self._within_vram([point])
            and advances_search(search_metrics([point], self.goal), parent_metrics, self.goal)
        )
        if not promising and not potential_progress:
            status = "failed_slo" if "over by" in why else "discarded"
            self.db.set_state(exp_id, ExperimentState.DISCARDED, status=status, slack=why)
            self.db.set_state(exp_id, ExperimentState.ARCHIVED, status=status, slack=why)
            return exp_id
        self.db.set_state(exp_id, ExperimentState.CONFIRMING)
        started = time.monotonic()
        confirmed = self.runner.confirm(work, self.goal)
        if confirmed.status == "measured":
            self.confirm_seconds = max(self.confirm_seconds, time.monotonic() - started)
        self._store(exp_id, "confirm", confirmed)
        if confirmed.status != "measured":
            self._fail(exp_id, confirmed.status, confirmed.error)
            return exp_id
        trials = [trial.per_concurrency for trial in confirmed.trials]
        quality = confirmed.trials[-1].quality if confirmed.trials else None
        decision = judge_confirmation(
            trials=trials,
            goal=self.goal,
            frontier=self._frontier_vectors(frontier),
            scales=scales,
            quality_ok=all(trial.quality and trial.quality.ok for trial in confirmed.trials),
            quality_reason=quality.reason if quality else "no quality result",
            quality_samples=[trial.quality for trial in confirmed.trials],
        )
        if (
            decision.status == "failed_slo"
            and not parent.feasible
            and self._within_vram(trials)
            and advances_search(decision.search_metrics, parent_metrics, self.goal)
        ):
            near = self.db.candidates("near_miss")
            directions = ["min"] * len(decision.search_metrics)
            scales = [max(1.0, abs(value)) for value in decision.search_metrics]
            comparable = [candidate for candidate in near if candidate.manifest.get("search_metrics")]
            if not any(
                dominates(candidate.manifest["search_metrics"], decision.search_metrics, directions,
                          noise_fraction=0.015, scales=scales)
                or within_noise(candidate.manifest["search_metrics"], decision.search_metrics, directions,
                                noise_fraction=0.015, scales=scales)
                for candidate in comparable
            ):
                decision.status = "near_miss"
                decision.reason = f"confirmed progress toward the latency target; {decision.reason}"
                decision.drop_ids = [
                    candidate.id for candidate in comparable
                    if dominates(decision.search_metrics, candidate.manifest["search_metrics"], directions,
                                 noise_fraction=0.015, scales=scales)
                ]
        if decision.status == "uncertain" and hasattr(self.runner, "repeat_trace"):
            remaining = self.runner.deadline
            if remaining is None or remaining - time.monotonic() > 2 * max(60, self.screen_seconds):
                with TemporaryDirectory(prefix="pareto-parent-control-") as directory:
                    control = Path(directory) / "checkout"
                    self.git.worktree_add(control, parent.commit_sha)
                    try:
                        trace = {c: [(r.prompt_index, r.offered_at_s) for r in records]
                                 for c, records in screen.trials[0].records.items()}
                        repeated = self.runner.repeat_trace(control, self.goal, trace)
                        self._store(exp_id, "parent-repeat", repeated)
                        if repeated.status == "measured":
                            self._store(exp_id, "candidate-repeat", self.runner.repeat_trace(work, self.goal, trace))
                    finally:
                        self.git.worktree_remove(control)
        self._record_decision(exp_id, sha, parent, work, decision, trials)
        return exp_id

    def _screen_idea(self, exp_id: str, work: Path) -> bool:
        from pareto_infer.engines.source import stage_source

        started = time.monotonic()
        experiments = self.root / ".pareto" / "experiments"
        report = experiments / exp_id / "idea.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        tree = None
        configuration = None
        status, reason = "passed", ""
        try:
            patch_file = work / "target" / "engine.patch"
            patch = patch_file.read_text() if patch_file.is_file() else ""
            if patch_file.is_file() and not patch.strip():
                raise ValueError("delete engine.patch to return to upstream source")
            recipe = self.root / ".pareto" / "native-build.sh"
            checkout = Path(stage_source(
                Path(self.source_checkout).parent, engine=_engine(work), patch=patch,
                recipe=recipe.read_text() if recipe.is_file() else "",
            )) if patch else Path(self.source_checkout)
            tree = GitStore(checkout)._run(["write-tree"]).strip()
            configuration = _config(work)
            for previous in sorted(experiments.glob("*/idea.json")):
                if status != "passed":
                    break
                screen_path = previous.with_name("screen.json")
                if previous == report or not screen_path.is_file():
                    continue
                previous_idea = json.loads(previous.read_text())
                if previous_idea.get("tree") == tree and previous_idea.get("configuration") == configuration and (
                    json.loads(screen_path.read_text()).get("status") == "measured"
                ):
                    status, reason = "discarded", f"same engine source and configuration already measured in {previous.parent.name}"
            if status == "passed" and self.idea_check:
                env = {key: value for key, value in os.environ.items()
                       if key not in {"VAST_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "RUNPOD_API_KEY"}}
                # The check is selected by the operator and runs outside the agent's worktree.
                with TemporaryDirectory(prefix="pareto-idea-") as directory:
                    GitStore(checkout)._run(["checkout-index", "--all", f"--prefix={directory}/"])
                    check = subprocess.run(
                        [*shlex.split(self.idea_check), directory, str(work / "target/hypothesis.yaml")],
                        cwd=self.root, env=env, capture_output=True, text=True, timeout=60,
                    )
                reason = (check.stdout + check.stderr).strip()[-2000:]
                if check.returncode:
                    status = "discarded" if check.returncode == 1 else "failed"
                    reason = reason or f"idea check exited with status {check.returncode}"
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            status, reason = "failed", str(exc)
        report.write_text(json.dumps({
            "status": status, "reason": reason, "tree": tree, "configuration": configuration,
            "seconds": time.monotonic() - started,
        }, indent=2) + "\n")
        if status == "discarded":
            self.db.set_state(exp_id, ExperimentState.DISCARDED, status=status, slack=reason)
            self.db.set_state(exp_id, ExperimentState.ARCHIVED, status=status, slack=reason)
        elif status == "failed":
            self._fail(exp_id, status, reason)
        return status == "passed"

    def _within_vram(self, trials) -> bool:
        from pareto_infer.evaluation.statistics import cautious

        cap = self.goal.constraints.max_vram_gb
        return cap is None or all(
            cautious([trial[conc]["vram_gb"] for trial in trials], "min") <= cap
            for conc in self.goal.concurrencies
        )

    def _record_decision(self, exp_id, sha, parent, work, decision, trials) -> None:
        vector = decision.vector
        if decision.status == "kept":
            self._retain(exp_id, sha, parent, work, "frontier", True, vector, decision, len(trials))
            return
        if decision.status in {"uncertain", "near_miss"}:
            self._retain(exp_id, sha, parent, work, decision.status, False, vector, decision, len(trials))
            return
        state = ExperimentState.FAILED if decision.status.startswith("failed") else ExperimentState.DISCARDED
        self.db.set_state(exp_id, state, status=decision.status, slack=decision.reason, error=decision.reason)
        self.db.set_state(exp_id, ExperimentState.ARCHIVED, status=decision.status, slack=decision.reason)

    def _retain(self, exp_id, sha, parent, work, status, feasible, vector, decision, confirmation_runs) -> None:
        occupied = set(self.git._run(["for-each-ref", "--format=%(refname:short)", "refs/pareto"]).splitlines())
        archive = self.root / ".pareto" / "candidates"
        counter = int(self.db.next_candidate_id().split("-")[-1])
        while True:
            cid = f"candidate-{counter:04d}"
            ref = f"refs/pareto/{cid}"
            if f"pareto/{cid}" not in occupied and not (archive / cid).exists():
                break
            counter += 1
        manifest = {
            "candidate_id": cid,
            "parent_id": parent.id,
            "commit": sha,
            "git_ref": ref,
            "experiment_id": exp_id,
            "configuration": _config(work),
            "validation": {
                "status": decision.status,
                "reason": decision.reason,
                "confirmation_runs": confirmation_runs,
                "estimate": "conservative_90",
                "slack": decision.slack,
            },
            "vector": vector,
            "search_metrics": decision.search_metrics,
        }
        path = self.root / ".pareto" / "candidates" / cid / "manifest.json"
        path.parent.mkdir(parents=True, exist_ok=False)
        shutil.copytree(self.root / ".pareto" / "experiments" / exp_id, path.parent / "evidence")
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        engine = str(_config(work).get("engine") or "")
        tp = int(_config(work).get("tensor_parallel") or 1)
        self.git.create_ref(ref, sha)
        self.db.finish_candidate(
            CandidateRow(
                id=cid,
                experiment_id=exp_id,
                parent_id=parent.id,
                git_ref=ref,
                commit_sha=sha,
                engine=engine,
                tensor_parallel=tp,
                status=status,
                feasible=feasible,
                uncertainty=decision.uncertainty,
                vector=vector,
                manifest=manifest,
            ),
            decision.drop_ids,
        )

    def _fail(self, exp_id: str, status: str, error: str) -> None:
        self.db.set_state(exp_id, ExperimentState.FAILED, status=status, error=error[:2000])
        self.db.set_state(exp_id, ExperimentState.ARCHIVED, status=status, error=error[:2000])

    def _validate_tree(self, work: Path, parent_sha: str, sha: str, stage: str) -> None:
        git = GitStore(work)
        if git._run(["rev-list", "--parents", "-n", "1", sha]).split() != [sha, parent_sha]:
            raise ValueError("agent must make exactly one commit on the selected parent")
        if git.dirty():
            raise ValueError("agent left uncommitted changes")
        changed = set(git.changed_paths(parent_sha, sha))
        outside = sorted(path for path in changed if not path.startswith("target/"))
        if outside:
            raise ValueError(f"commit touches files outside target/: {', '.join(outside)}")
        target = work / "target"
        if any(path.is_symlink() for path in [target, *target.rglob("*")]):
            raise ValueError("target must contain regular files and directories")
        if "target/hypothesis.yaml" not in changed or len(changed) < 2:
            raise ValueError("commit must change the hypothesis and the configuration under test")
        search = self.goal.search
        for path in changed - {"target/hypothesis.yaml"}:
            allowed = (
                (path == "target/engine_config.yaml" and search.tune_cli_flags and stage != "kernels")
                or (path == "target/engine.patch" and stage == "research" and self.source_checkout)
                or (path == "target/plugin.py" and search.write_custom_kernels and stage == "kernels")
                or (path.startswith("target/kernel_configs/") and search.tune_kernel_configs and stage == "kernels")
            )
            if not allowed:
                raise ValueError(f"stage {stage} cannot edit {path}")
        config = _config(work)
        if set(config) - {"engine", "tensor_parallel", "args", "env"}:
            raise ValueError("unsupported engine configuration fields")
        if config.get("env"):
            raise ValueError("candidate environment overrides are unsupported")
        tp = config.get("tensor_parallel", 1)
        if type(tp) is not int or not 1 <= tp <= len(self.goal.gpus):
            raise ValueError("tensor_parallel must fit the run's GPU count")
        engine = str(config.get("engine") or "")
        if engine not in self.goal.allowed_engines:
            raise ValueError(
                f"engine {engine!r} is not in the compatible set {self.goal.allowed_engines}. "
                "See .pareto/engines.json for why others were excluded."
            )
        denied = set(DENY_ALWAYS)
        if not self.goal.search.allow_quantization:
            denied.update({"quantization", "load_format", "kv_cache_dtype"})
        if not self.goal.search.allow_speculative:
            denied.update({"speculative_model", "speculative_config", "num_speculative_tokens"})
        args = config.get("args") or {}
        if not isinstance(args, dict) or any(not isinstance(key, str) for key in args):
            raise ValueError("engine args must be a mapping with string keys")
        if args.get("dtype", self.goal.dtype) != self.goal.dtype:
            raise ValueError("candidate dtype must match the goal")
        found = sorted(denied & set(args))
        if found:
            raise ValueError(f"bench-owned or disabled flags in args: {', '.join(found)}")
        if engine not in ADAPTERS:
            raise ValueError(f"no adapter for {engine}")
        adapter = ADAPTERS[engine]
        command = adapter.command(self.goal.model_id, config, self.goal.port, self.goal.gpus)
        for key, value in args.items():
            if key == "dtype" and engine == "trtllm":
                continue
            without_key = {**config, "args": {k: v for k, v in args.items() if k != key}}
            if value is not None and command == adapter.command(
                self.goal.model_id, without_key, self.goal.port, self.goal.gpus
            ):
                raise ValueError(f"{engine} does not apply the configured argument {key!r}")
        plugin = work / "target" / "plugin.py"
        if plugin.exists():
            ast.parse(plugin.read_text())
    def _validate_target(self, target: str) -> None:
        import re

        names = {obj.metric for obj in self.goal.objectives} | set(self.goal.objective_names())
        names.update(key for key, value in vars(self.goal.constraints).items() if value is not None)
        names.update(name.removesuffix("_ms") for name in names.copy())
        if not names.intersection(re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*", target)):
            raise ValueError("hypothesis target must name a metric in the goal")
        for concurrency in re.findall(r"\bc\s*=\s*(\d+)", target):
            if int(concurrency) not in self.goal.concurrencies:
                raise ValueError("hypothesis target names a concurrency outside the goal")

    def _research(self, engine: str, binding: str, stage: str) -> str:
        dest = self.root / ".pareto" / "research" / "brief.md"
        arch = ""
        model_path = self.root / ".pareto" / "model.json"
        if model_path.exists():
            import json

            arch = " ".join(json.loads(model_path.read_text()).get("architectures") or [])
        query_list = queries_for(arch, engine or self.goal.baseline_engine or "", binding, stage)
        try:
            return self.research(dest, query_list)
        except Exception as exc:
            dest.parent.mkdir(parents=True, exist_ok=True)
            text = f"# Research brief\n\nLookup failed: {exc}\n\nDo not invent papers.\n"
            dest.write_text(text)
            return text

    def _write_prompt(self, exp_id, work, parent, stage, stages, brief, binding) -> Path:
        prompt = work / "PROMPT.md"
        frontier_lines = [
            f"- {cand.id} {cand.engine} vector={cand.vector}"
            for cand in self.db.candidates()
            if cand.status == "frontier"
        ] or ["- none yet"]
        remaining = parent.manifest.get("validation", {}).get("slack") or []
        means = self.db.measurement_means()
        recent_lines = [
            f"- {row.id} {row.stage}: {row.status}, {row.hypothesis.get('change', '')}. "
            f"{(row.slack or row.error).splitlines()[0] if row.slack or row.error else ''} " +
            ", ".join(f"{tier} c={conc} {metric}={value:.2f}"
                      for (experiment, tier, conc, metric), value in means.items()
                      if experiment == row.id and metric in {o.metric for o in self.goal.objectives})
            for row in self.db.recent_experiments(64)
            if row.status
        ] or ["- No completed experiments"]
        prior_path = self.root / ".pareto" / "prior-result.json"
        prior_lines = ["Historical candidate from a separate run. Re-measure on this version and scoring protocol.", prior_path.read_text()] if prior_path.is_file() else []
        replay_lines = []
        if self.source_checkout and parent.engine == "sglang":
            command = [sys.executable, "-m", "pareto_infer", "replay", "--run-root", str(self.root), "--parent", parent.id]
            replay_lines.append(f"Optional inner loop: after writing a candidate patch, run {shlex.join(command)} "
                                "from this worktree. Repeat as needed.")
        text = "\n".join(
            [
                "# Experiment",
                "",
                f"Experiment: {exp_id}",
                f"Parent: {parent.id} ({parent.commit_sha})",
                f"Parent status: {parent.status}",
                f"Parent SLO misses: {'; '.join(remaining) or 'none recorded'}",
                f"Stage: {stage}",
                f"Open stages: {', '.join(sorted(stages))}",
                f"Binding constraint: {binding or 'none'}",
                f"Model: {self.goal.model_id}",
                f"Allowed engines: {', '.join(self.goal.allowed_engines)}",
                f"Constraints: {self.goal.constraints}",
                f"Objectives: {', '.join(self.goal.objective_names())}",
                *([f"Run target: {self.target_speedup:g}× the original measured baseline. Keep confirmed smaller wins and build on them."]
                  if self.target_speedup else []),
                "",
                "Read program.md. Edit only target/. Write target/hypothesis.yaml.",
                *([
                    *replay_lines,
                    f"Pinned upstream source: {self.source_checkout}",
                    "Choose your own experiment. Inspect the timings and previous results. Start with simple, testable changes.",
                    "You may tune target/engine_config.yaml, edit source, or combine the two when the idea requires it.",
                    "For source edits, submit a cumulative Git diff against the upstream commit as target/engine.patch.",
                    "If this run has an operator native build recipe, you may also patch supported native kernel sources.",
                    "Use a temporary copy if editing upstream files. Leave the shared checkout untouched.",
                    f"Check supported launch arguments and forced options in {Path(__file__).parent / 'engines/base.py'} before proposing flags.",
                    "Use prior results to avoid repeating a failed mechanism unless new evidence changes the prediction.",
                    "Edits to Triton decode_attention.py receive a captured-shape parent/candidate GPU replay. Set replay: false in hypothesis.yaml to skip.",
                    "See experiments/*/decode-replay.json for per-shape timings and numerical comparison.",
                    "Candidate environment overrides are unsupported.",
                    *prior_lines,
                    *self._timing_context(parent),
                ] if stage == "research" else []),
                "One commit, then stop. Do not launch the server and do not decide whether the edit worked.",
                "",
                "Frontier:",
                *frontier_lines,
                "",
                "Recent experiments:",
                *recent_lines,
                "",
                brief,
            ]
        )
        prompt.write_text(text)
        mirror = self.root / "PROMPT.md"
        mirror.write_text(text)
        return prompt

    def _timing_context(self, parent: CandidateRow) -> list[str]:
        root = self.root / ".pareto"
        measurement = (root / "experiments" / parent.experiment_id / "confirm.json"
                       if parent.experiment_id else root / "baseline" / "measurement.json")
        if not measurement.is_file():
            return []
        data = json.loads(measurement.read_text())
        lines = ["", "Parent benchmark timings (client-observed, including queueing and transport):"]
        for concurrency in self.goal.concurrencies:
            key = str(concurrency)
            stats = [trial["per_concurrency"][key] for trial in data["trials"] if key in trial["per_concurrency"]]
            records = [record for trial in data["trials"] for record in trial.get("records", {}).get(key, [])
                       if record["ok"] and record["in_window"]]
            if stats:
                lines.append(f"- c={key}: trials " + ", ".join(
                    f'{s["output_tok_s"]:.1f} output tok/s, p99 first token {s["ttft_p99_ms"]:.0f} ms, '
                    f'p99 inter-token {s["itl_p99_ms"]:.1f} ms, peak VRAM {s["vram_gb"]:.1f} GB'
                    for s in stats
                ))
            busy = [s["gpu_busy_mean_pct"] for s in stats if "gpu_busy_mean_pct" in s]
            if busy:
                lines.append(f"- c={key}: sampled GPU utilization during throughput measurement {sum(busy)/len(busy):.1f}%.")
            if records:
                first = sum(r["ttft_ms"] for r in records) / len(records)
                rest = sum(sum(r["itl_ms"]) for r in records) / len(records)
                lines.append(f"- c={key}: average {first:.0f} ms before first token and "
                             f"{rest:.0f} ms between first and last streamed token.")
        profile = measurement.parent / "kernel-profile.txt"
        if profile.is_file():
            lines.extend(["Selected parent GPU kernel timings and scheduler batches from an unscored diagnostic:", profile.read_text()])
        scheduler = measurement.parent / "scheduler-samples.json"
        if scheduler.is_file():
            lines.extend(["Parent SGLang logged batch sizes and queue-depth histograms:", scheduler.read_text()])
        lines.append(f"Full local measurements and experiment history: {root}")
        return lines

    def _store(self, exp_id: str, tier: str, result) -> None:
        path = self.root / ".pareto" / "experiments" / exp_id / f"{tier}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(result), indent=2) + "\n")
        for trial_index, trial in enumerate(result.trials):
            for conc, stats in trial.per_concurrency.items():
                for metric, value in stats.items():
                    self.db.add_measurement(exp_id, tier, trial_index, conc, metric, float(value), str(path.relative_to(self.root)))

    def _frontier_vectors(self, frontier) -> list[tuple[str, list[float]]]:
        return [(cand.id, cand.vector) for cand in frontier if cand.vector]

    def _scales(self) -> list[float]:
        names = self.goal.objective_names()
        baseline = next((cand.vector for cand in self.db.candidates() if cand.id == "candidate-0000"), [])
        return [abs(value) or 1.0 for value in baseline] if baseline else [1.0] * len(names)

    def hypervolume(self) -> float:
        frontier = [cand for cand in self.db.candidates() if cand.status == "frontier" and cand.vector]
        baseline = next((cand for cand in self.db.candidates() if cand.id == "candidate-0000" and cand.vector), None)
        if baseline is None or not frontier:
            return 0.0
        directions = self.goal.directions()
        points = [to_maximization(cand.vector, directions) for cand in frontier]
        ref = nadir_from_baseline(baseline.vector, directions)
        return hypervolume(points, ref)


def _head(work: Path) -> str:
    store = GitStore(work)
    return store.head()


def _config(work: Path) -> dict:
    config = yaml.safe_load((work / "target" / "engine_config.yaml").read_text())
    if not isinstance(config, dict):
        raise ValueError("engine config must be a mapping")
    return config


def _engine(work: Path) -> str:
    return str(_config(work).get("engine") or "")

