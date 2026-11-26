import yaml

from pareto_infer.evaluation.correctness import QualityResult
from pareto_infer.evaluation.runner import EvalResult, TrialResult
from pareto_infer.hardware import Gpu, Hardware
from pareto_infer.model_info import ModelInfo
from pareto_infer.prepare import initialize
from pareto_infer.spec import load_goal
from pareto_infer.storage.database import Database
from pareto_infer.storage.git_store import GitStore
from pareto_infer.supervisor import Supervisor


def _stats(goodput: float, ttft: float = 40.0, itl: float = 8.0) -> dict[int, dict[str, float]]:
    return {
        conc: {
            "goodput_tok_s": goodput * conc,
            "output_tok_s": goodput * conc,
            "ttft_p99_ms": ttft,
            "itl_p99_ms": itl,
            "vram_gb": 20.0,
        }
        for conc in (1, 8, 32)
    }


class _Agent:
    def run(self, prompt_path, cwd, timeout):
        parent = prompt_path.read_text().split("Parent: ", 1)[1].split(" ", 1)[0]
        path = cwd / "target" / "engine_config.yaml"
        data = yaml.safe_load(path.read_text())
        data["args"]["max_num_seqs"] = data["args"].get("max_num_seqs", 32) + 1
        path.write_text(yaml.safe_dump(data))
        (cwd / "target" / "hypothesis.yaml").write_text(
            yaml.safe_dump(
                {
                    "parent_id": parent,
                    "stage": "runtime",
                    "target": "goodput_tok_s",
                    "expected": "higher goodput inside the SLO",
                    "change": "raise max_num_seqs",
                }
            )
        )
        GitStore(cwd).commit(["target"], "raise max_num_seqs")
        return type("Result", (), {"ok": True, "output": "committed"})()


class _Runner:
    def __init__(self, screen_goodput: float, confirm_goodput: float):
        self.screen_goodput = screen_goodput
        self.confirm_goodput = confirm_goodput

    def screen(self, work, goal):
        return _measured(self.screen_goodput)

    def confirm(self, work, goal):
        return EvalResult(
            "measured",
            "",
            [_trial(self.confirm_goodput), _trial(self.confirm_goodput), _trial(self.confirm_goodput + 1)],
        )


def _trial(goodput: float) -> TrialResult:
    return TrialResult(_stats(goodput), QualityResult(1.0, 0.0, 2, True))


def _measured(goodput: float) -> EvalResult:
    return EvalResult("measured", "", [_trial(goodput)])


def _research(dest, queries):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("# Research brief\n\nNo papers in this test.\n")
    return dest.read_text()


def _repo(tmp_path):
    hardware = Hardware(gpus=[Gpu(0, "NVIDIA H100 80GB", 80, (9, 0))], sheet_bandwidth_gbps=3350)
    model = ModelInfo(
        "meta-llama/Llama-3.1-8B-Instruct",
        ("LlamaForCausalLM",),
        "bfloat16",
        None,
        None,
        8.0,
        15.0,
        "test",
        [],
    )
    initialize(
        tmp_path,
        model=model.model_id,
        workload="chat-short",
        ttft_p99_ms=200,
        itl_p99_ms=30,
        hardware=hardware,
        model_info=model,
    )
    return load_goal(tmp_path / "pareto.yaml")


def test_a_keep_gets_a_ref_and_a_failure_does_not_delete_it(tmp_path):
    goal = _repo(tmp_path)
    db = Database(tmp_path / ".pareto" / "state.db")
    git = GitStore(tmp_path)
    baseline = git.rev_parse("refs/pareto/candidate-0000")
    supervisor = Supervisor(
        tmp_path,
        goal,
        db,
        git,
        _Runner(10, 10),
        agent=_Agent(),
        research=_research,
    )
    supervisor.step()
    kept = db.candidates("frontier")
    assert len(kept) == 1
    assert git.rev_parse(kept[0].git_ref) == kept[0].commit_sha
    assert git.rev_parse("refs/pareto/candidate-0000") == baseline

    dominated = Supervisor(
        tmp_path,
        goal,
        db,
        git,
        _Runner(1, 1),
        agent=_Agent(),
        research=_research,
    )
    dominated.step()
    assert [cand.id for cand in db.candidates("frontier")] == [kept[0].id]
    assert git.rev_parse(kept[0].git_ref) == kept[0].commit_sha
    db.close()


def test_interrupted_experiment_is_not_a_keep(tmp_path):
    goal = _repo(tmp_path)
    db = Database(tmp_path / ".pareto" / "state.db")
    git = GitStore(tmp_path)
    ref = git.rev_parse("refs/pareto/candidate-0000")
    exp = db.create_experiment("candidate-0000", "runtime")
    db.set_state(exp, __import__("pareto_infer.state", fromlist=["ExperimentState"]).ExperimentState.SCREENING)
    supervisor = Supervisor(tmp_path, goal, db, git, _Runner(1, 1), agent=_Agent(), research=_research)
    marked = supervisor.recover()
    assert marked == [exp]
    row = next(item for item in db.recent_experiments(5) if item.id == exp)
    assert row.status == "failed"
    assert git.rev_parse("refs/pareto/candidate-0000") == ref
    assert db.candidates("frontier") == []
    db.close()


def test_manual_commit_uses_same_confirmation_failure_path(tmp_path):
    class FailingConfirmation(_Runner):
        def confirm(self, work, goal):
            return EvalResult("crash", "server exited")

    goal = _repo(tmp_path)
    db = Database(tmp_path / ".pareto" / "state.db")
    supervisor = Supervisor(tmp_path, goal, db, GitStore(tmp_path), FailingConfirmation(10, 10), research=_research)
    try:
        exp_id = supervisor.step()
        work = tmp_path / ".pareto" / "worktrees" / exp_id
        _Agent().run(work / "PROMPT.md", work, 1)
        supervisor.resume_after_commit(exp_id)
        exp = db.recent_experiments(1)[0]
        assert (exp.state, exp.status, exp.error) == ("ARCHIVED", "crash", "server exited")
        assert not work.exists()
        assert not (tmp_path / ".pareto" / "WAITING").exists()
        assert db.candidates("frontier") == []
    finally:
        db.close()


def test_rejects_two_commits_before_starting_runner(tmp_path):
    class DoubleCommit(_Agent):
        def run(self, prompt_path, cwd, timeout):
            result = super().run(prompt_path, cwd, timeout)
            GitStore(cwd)._run(["commit", "--allow-empty", "-m", "extra commit"])
            return result

    goal = _repo(tmp_path)
    db = Database(tmp_path / ".pareto" / "state.db")
    try:
        supervisor = Supervisor(tmp_path, goal, db, GitStore(tmp_path), None, agent=DoubleCommit(), research=_research)
        supervisor.step()
        exp = db.recent_experiments(1)[0]
        assert exp.status == "foul"
        assert "exactly one commit" in exp.error
    finally:
        db.close()


def test_retains_conservative_vector_and_confirmation_evidence(tmp_path):
    import json

    goal = _repo(tmp_path)
    db = Database(tmp_path / ".pareto" / "state.db")
    try:
        supervisor = Supervisor(tmp_path, goal, db, GitStore(tmp_path), _Runner(10, 10), agent=_Agent(), research=_research)
        supervisor.step()
        kept, = db.candidates("frontier")
        assert kept.vector[0] < 10
        directory = tmp_path / ".pareto" / "candidates" / kept.id
        manifest = json.loads((directory / "manifest.json").read_text())
        assert manifest["vector"] == kept.vector
        assert manifest["validation"]["confirmation_runs"] == 3
        assert len(json.loads((directory / "evidence" / "confirm.json").read_text())["trials"]) == 3
    finally:
        db.close()


def test_export_requires_holdout_and_uses_archived_command(tmp_path):
    import pytest

    from pareto_infer.export.bundle import write_bundle
    from pareto_infer.export.validate import validate_candidate

    class HoldoutRunner(_Runner):
        def baseline(self, work, goal, *, holdout):
            assert holdout
            return self.confirm(work, goal)

        def holdout(self, work, goal):
            return self.confirm(work, goal)

    goal = _repo(tmp_path)
    db = Database(tmp_path / ".pareto" / "state.db")
    try:
        runner = HoldoutRunner(10, 10)
        supervisor = Supervisor(tmp_path, goal, db, GitStore(tmp_path), runner, agent=_Agent(), research=_research)
        supervisor.step()
        kept, = db.candidates("frontier")
        out = tmp_path / "bundle"
        with pytest.raises(ValueError, match="passing holdout"):
            write_bundle(tmp_path, kept.id, out)
        assert not out.exists()
        assert validate_candidate(tmp_path, goal, db, runner, kept.id)
        write_bundle(tmp_path, kept.id, out)
        assert "--max-num-seqs 33" in (out / "serve.sh").read_text()
        assert (out / "holdout.json").exists()
        assert db.candidates("frontier")[0].id == kept.id
    finally:
        db.close()


def test_progress_uses_recorded_measurements_and_shows_keeps(tmp_path):
    from pareto_infer.progress import write_progress

    goal = _repo(tmp_path)
    db = Database(tmp_path / ".pareto" / "state.db")
    try:
        supervisor = Supervisor(tmp_path, goal, db, GitStore(tmp_path), _Runner(11, 12), agent=_Agent(), research=_research)
        supervisor.step()
        report = write_progress(db, goal, tmp_path / "progress.html").read_text()
        assert "exp-0001 · screen · 11" in report
        assert "exp-0001 · confirm · 12.333" in report
        assert "candidate-0001 · kept" in report
        assert "raise max_num_seqs" in report
    finally:
        db.close()


def test_latency_progress_becomes_parent_until_a_feasible_candidate_exists(tmp_path):
    import json

    import pytest

    from pareto_infer.export.bundle import write_bundle
    from pareto_infer.frontier.dominance import search_metrics
    from pareto_infer.run_result import write_run_result

    class LatencyRunner:
        latency = 300.0

        def screen(self, work, goal):
            return EvalResult("measured", trials=[self.trial()])

        def confirm(self, work, goal):
            return EvalResult("measured", trials=[self.trial() for _ in range(3)])

        def trial(self):
            return TrialResult(_stats(10, ttft=self.latency), QualityResult(1.0, 0.0, 2, True))

    goal = _repo(tmp_path)
    db = Database(tmp_path / ".pareto" / "state.db")
    runner = LatencyRunner()
    try:
        db.record_baseline([10, 80, 320], False, {
            "search_metrics": search_metrics([_stats(10, ttft=500)], goal)
        })
        supervisor = Supervisor(tmp_path, goal, db, GitStore(tmp_path), runner, agent=_Agent(), research=_research)
        supervisor.step()
        near, = db.candidates("near_miss")
        assert db.candidates("frontier") == []
        assert db.recent_experiments(1)[0].status == "near_miss"
        with pytest.raises(ValueError, match="search-only"):
            write_bundle(tmp_path, near.id, tmp_path / "deployment")

        result_path = tmp_path / ".pareto" / "reports" / "run-result.json"
        message = write_run_result(db, goal, result_path, "experiment limit reached", 1)
        assert "Goal not met" in message
        assert "ttft_p99 over by 100.0 ms" in message
        result = json.loads(result_path.read_text())
        assert result["best_confirmed"]["candidate_id"] == near.id
        assert result["best_confirmed"]["feasible"] is False
        assert result["frontier"] == []

        runner.latency = 150
        supervisor.step()
        accepted, = db.candidates("frontier")
        assert accepted.parent_id == near.id
        assert accepted.feasible
        assert "Goal met" in write_run_result(db, goal, result_path, "time limit reached", 2)
        result = json.loads(result_path.read_text())
        assert result["feasible_improvement_confirmed"]
        assert result["best_confirmed"]["candidate_id"] == accepted.id
    finally:
        db.close()


def test_budget_exhausted_reports_when_no_measurement_exists(tmp_path, monkeypatch, capsys):
    import json

    from pareto_infer.cli import main

    _repo(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PARETO_GPU_PROVIDER", "local")

    assert main(["run", "--max-experiments", "0"]) == 0
    assert "No confirmed configuration was measured" in capsys.readouterr().out
    path = tmp_path / ".pareto/reports/run-result.json"
    report = json.loads(path.read_text())
    assert report["outcome"] == "no_confirmed_result"
    assert report["stop_reason"] == "experiment limit reached"
    assert report["best_confirmed"] is None


def test_codex_preset_commits_only_the_proposal(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from pareto_infer.agents import codex

    _repo(tmp_path)
    git = GitStore(tmp_path)
    parent = git.head()
    work = tmp_path / ".pareto" / "worktrees" / "codex-test"
    git.worktree_add(work, parent)
    prompt = work / "PROMPT.md"
    prompt.write_text("Propose a change")
    original_run = codex.subprocess.run

    def run(command, *args, **kwargs):
        if command[0] != "codex":
            return original_run(command, *args, **kwargs)
        assert "Leave your proposed target edits" in command[-1]
        (work / "target" / "hypothesis.yaml").write_text("stage: runtime\ntarget: goodput_tok_s_c8\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.chdir(work)
    monkeypatch.setattr(sys, "argv", ["codex", str(prompt)])
    monkeypatch.setattr(codex.subprocess, "run", run)
    assert codex.main() == 0
    proposal = GitStore(work).head()
    assert GitStore(work).changed_paths(parent, proposal) == ["target/hypothesis.yaml"]
    assert yaml.safe_load((work / "target" / "hypothesis.yaml").read_text())["target"] == "goodput_tok_s at c=8"


def test_source_research_accepts_config_source_or_both(tmp_path):
    goal = _repo(tmp_path)
    git = GitStore(tmp_path)
    db = Database(tmp_path / ".pareto" / "state.db")
    try:
        runner = _Runner(10, 10)
        runner.source_checkout = str(tmp_path / "upstream")
        supervisor = Supervisor(tmp_path, goal, db, git, runner)
        parent = git.rev_parse("refs/pareto/candidate-0000")
        for edits in ("config", "patch", "both"):
            work = tmp_path / edits
            git.worktree_add(work, parent)
            target = work / "target"
            (target / "hypothesis.yaml").write_text("change: test\n")
            if edits != "patch":
                path = target / "engine_config.yaml"
                config = yaml.safe_load(path.read_text())
                config["args"]["max_num_seqs"] += 1
                path.write_text(yaml.safe_dump(config))
            if edits != "config":
                (target / "engine.patch").write_text("test patch\n")
            local = GitStore(work)
            local.commit(["target"], "research idea")
            supervisor._validate_tree(work, parent, local.rev_parse("HEAD"), "research")
            git.worktree_remove(work)
    finally:
        db.close()
