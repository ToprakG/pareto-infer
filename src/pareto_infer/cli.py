"""pareto-infer command line."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from dataclasses import replace
import time
from pathlib import Path

from pareto_infer.agents.command import PRESETS, CommandAgent
from pareto_infer.export.bundle import write_bundle
from pareto_infer.export.validate import holdout_passed, validate_candidate
from pareto_infer.gpu import link_from_env, load_dotenv, resolve_link
from pareto_infer.prepare import initialize
from pareto_infer.progress import write_progress
from pareto_infer.run_result import write_run_result
from pareto_infer.research.sources import build_brief, queries_for
from pareto_infer.spec import _parse_ms, load_goal
from pareto_infer.storage.database import Database
from pareto_infer.storage.git_store import GitStore
from pareto_infer.supervisor import Supervisor
from pareto_infer.vast import ensure_vast, prepare_remote, release_vast


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pareto-infer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    init = sub.add_parser("init", help="Resolve the model, pick compatible engines, write the baseline")
    init.add_argument("--model", required=True)
    init.add_argument("--eager-prefill", action="store_true", help="Disable SGLang prefill CUDA graph capture.")
    init.add_argument("--workload", default="chat-medium")
    init.add_argument("--ttft-p99", default=None)
    init.add_argument("--itl-p99", default=None)
    init.add_argument("--concurrency", type=int, action="append")
    init.add_argument("--tp", type=int)
    init.add_argument("--port", type=int, default=8000)
    init.add_argument("--max-vram-gb", type=float, default=None)
    init.add_argument(
        "--engine",
        action="append",
        default=[],
        help="Optional restriction. Omit it and the registry chooses every compatible engine.",
    )

    run = sub.add_parser("run", help="Supervise experiments. Bring your own agent, or pass a command.")
    run.add_argument("--agent", choices=sorted(PRESETS), default=None)
    run.add_argument("--agent-cmd", default=None, help="Shell command. Use {prompt} for the prompt file.")
    run.add_argument("--target-speedup", type=float, help="Stop when a confirmed rate reaches this multiple of baseline.")
    run.add_argument("--max-hours", type=float, default=None)
    run.add_argument("--max-experiments", type=int, default=None)
    run.add_argument("--plot", action="store_true", help="Refresh the progress graph after each experiment.")
    run.add_argument("--keep-gpu", action="store_true", help="Do not destroy the Vast instance when the run ends.")
    run.add_argument("--engine-source", action="store_true", help="Run implementation trials against pinned engine source.")
    run.add_argument("--native-build", type=Path, help="Operator shell recipe for native source candidates.")
    run.add_argument("--idea-check", help="Operator command for source screening. Receives checkout and hypothesis paths.")

    gpu = sub.add_parser("gpu", help="Rent or destroy the GPU in .env")
    gpu_sub = gpu.add_subparsers(dest="gpu_cmd", required=True)
    gpu_sub.add_parser("up", help="Rent a Vast instance under VAST_MAX_DPH, or attach to VAST_INSTANCE_ID")
    gpu_sub.add_parser("down", help="Destroy the Vast instance from this run and stop the bill")
    gpu_sub.add_parser("status", help="Show the instance id, host, and price")

    replay_cmd = sub.add_parser("replay", help="Compare the working SGLang decode patch with its parent on the attached GPU")
    replay_cmd.add_argument("--run-root", type=Path, required=True)
    replay_cmd.add_argument("--parent", required=True)
    sub.add_parser("status")
    sub.add_parser("frontier")
    sub.add_parser("history")
    plot = sub.add_parser("plot", help="Graph recorded measurements and experiment outcomes")
    plot.add_argument("--target-speedup", type=float)
    plot.add_argument("--out", type=Path, default=Path(".pareto/reports/progress.html"))

    validate = sub.add_parser("validate")
    validate.add_argument("--candidate", required=True)

    export = sub.add_parser("export")
    export.add_argument("--candidate", required=True)
    export.add_argument("--out", required=True)

    research = sub.add_parser("research", help="Fetch papers and implementations into .pareto/research/brief.md")
    research.add_argument("query", nargs="*")

    args = parser.parse_args(argv)
    root = Path.cwd()
    load_dotenv(root / ".env")
    if args.cmd == "replay":
        from tempfile import TemporaryDirectory
        from pareto_infer.search.replay import replay
        from pareto_infer.evaluation.runner import ServingRunner

        run_root = args.run_root.resolve()
        context = json.loads((run_root / ".pareto/replay-context.json").read_text())
        load_dotenv(run_root / ".env")
        goal = load_goal(run_root / "pareto.yaml")
        db = Database(run_root / ".pareto/state.db")
        try:
            parent = next((c for c in db.candidates() if c.id == args.parent), None)
        finally:
            db.close()
        if parent is None or parent.engine != "sglang":
            parser.error("select an archived SGLang parent candidate")
        if not (root / "target/engine.patch").is_file():
            parser.error("write target/engine.patch in this worktree first")
        parent_dir = (run_root / ".pareto/experiments" / parent.experiment_id if parent.experiment_id
                      else run_root / ".pareto/baseline")
        runner = ServingRunner(context["model_path"], goal.port, goal.gpus, run_root,
                               source_checkout=context["source_checkout"], link=resolve_link(link_from_env()))
        git = GitStore(run_root)
        with TemporaryDirectory(prefix="pareto-replay-") as directory:
            checkout = Path(directory) / "parent"
            git.worktree_add(checkout, parent.commit_sha)
            try:
                result = replay(runner, goal, checkout, root, parent_dir)
            finally:
                git.worktree_remove(checkout)
        print(json.dumps(result, indent=2))
        return 0
    if args.cmd == "init":
        if (root / ".pareto" / "state.db").exists():
            parser.error("this directory already contains a Pareto Infer run")
        _attach_vast(root)
        goal = initialize(
            root,
            model=args.model,
            workload=args.workload,
            ttft_p99_ms=_parse_ms(args.ttft_p99),
            itl_p99_ms=_parse_ms(args.itl_p99),
            max_vram_gb=args.max_vram_gb,
            include_engines=args.engine or None,
            concurrencies=args.concurrency,
            tensor_parallel=args.tp,
            port=args.port,
            eager_prefill=args.eager_prefill,
        )
        report = json.loads((root / ".pareto" / "engines.json").read_text())
        link = resolve_link(link_from_env())
        where = "this machine" if not link.remote else f"{link.provider} {link.user}@{link.host or '(no host yet)'}:{link.port}"
        print(f"gpus: {where}")
        for note in link.notes:
            print(f"gpu: {note}")
        print(f"baseline engine: {goal.baseline_engine}")
        print(f"compatible: {', '.join(goal.allowed_engines)}")
        for verdict in report["verdicts"]:
            if not verdict["supported"]:
                print(f"excluded {verdict['name']}: {'; '.join(verdict['reasons'])}")
        print("Open this directory in your coding agent and tell it to read program.md.")
        return 0
    if args.cmd == "research":
        goal = load_goal(root / "pareto.yaml")
        query = " ".join(args.query).strip()
        query_list = [query] if query else queries_for("", goal.baseline_engine or "", "", "runtime")
        path = root / ".pareto" / "research" / "brief.md"
        print(build_brief(path, query_list))
        return 0
    if args.cmd in {"validate", "export", "run"}:
        state = root / ".pareto" / "state.db"
        if not state.is_file():
            parser.error("run pareto-infer init first")
        with (state.parent / "run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error("another supervisor or validation is active")
            if args.cmd == "run":
                return _run(root, args)
            return _validate(root, args)
    if args.cmd in {"status", "frontier", "history", "plot"}:
        return _report(root, args)
    if args.cmd == "gpu":
        return _gpu(root, args)
    parser.error(args.cmd)
    return 2


def _run(root: Path, args) -> int:
    goal = load_goal(root / "pareto.yaml")
    if args.max_hours is not None:
        goal = replace(goal, max_hours=args.max_hours)
    deadline = time.monotonic() + goal.max_hours * 3600
    if args.target_speedup is not None and (
        not 1 < args.target_speedup < float("inf")
        or len(goal.objective_names()) != 1 or goal.directions() != ["max"]
    ):
        print("A speedup target requires one maximized objective and a finite multiplier above 1.")
        return 2
    command = args.agent_cmd or (PRESETS[args.agent] if args.agent else goal.agent_command)
    agent = CommandAgent(command) if command else None
    link = link_from_env()
    attached = bool((os.environ.get("VAST_INSTANCE_ID") or "").strip() or link.host)
    if link.provider == "vast" and agent is None and not attached:
        print("Refusing to rent a GPU with no agent command. Pass --agent or --agent-cmd. An idle instance still bills.")
        return 2
    db = Database(root / ".pareto" / "state.db")
    git = GitStore(root)
    from pareto_infer.evaluation.runner import ServingRunner

    completed = 0
    result_path = root / ".pareto" / "reports" / "run-result.json"
    model_path = goal.model_id
    pin = Path("/dev/shm/pareto-infer") / goal.model_id.replace("/", "--")
    if pin.exists():
        model_path = str(pin)
    try:
        source_checkout = _source_checkout(root, goal, db, requested=args.engine_source, build=args.native_build)
        if args.idea_check and source_checkout is None:
            raise RuntimeError("idea checks require a pinned source run")
        if link.provider == "vast":
            setup_started = time.monotonic()
            session = ensure_vast(root)
            print(session.summary())
            engine = goal.baseline_engine or "vllm"
            version, model_path = prepare_remote(link_from_env(), goal.model_id, engine,
                                                 require_avx=source_checkout is not None and engine == "sglang")
            print(f"remote engine {engine} {version}")
            from pareto_infer.hardware import detect_hardware

            device = detect_hardware(resolve_link(link_from_env()))
            runtime = {
                "engine": engine,
                "engine_version": version,
                "gpus": [gpu.name for gpu in device.gpus],
            }
            runtime_path = root / ".pareto" / "runtime.json"
            if runtime_path.exists() and json.loads(runtime_path.read_text()) != runtime:
                raise RuntimeError("engine version or GPU changed. Initialize a fresh run for comparable results.")
            runtime_path.write_text(json.dumps(runtime, indent=2) + "\n")
            print(f"GPU setup and checkpoint staging took {time.monotonic() - setup_started:.0f}s.", flush=True)
            if args.keep_gpu:
                os.environ["PARETO_GPU_DESTROY"] = "never"
        link = resolve_link(link_from_env())
        runner = ServingRunner(model_path, goal.port, goal.gpus, root, link=link, deadline=deadline,
                               source_checkout=source_checkout)
        if source_checkout and goal.baseline_engine == "sglang":
            (root / ".pareto/replay-context.json").write_text(json.dumps({
                "source_checkout": str(source_checkout), "model_path": model_path,
            }))
        supervisor = Supervisor(root, goal, db, git, runner, agent=agent, idea_check=args.idea_check,
                                target_speedup=args.target_speedup)
        interrupted = supervisor.recover()
        if interrupted:
            print(f"marked interrupted: {', '.join(interrupted)}")
        if args.plot:
            write_progress(db, goal, root / ".pareto" / "reports" / "progress.html", target_speedup=args.target_speedup)
        baseline_seconds = None
        if time.monotonic() < deadline and args.max_experiments != 0:
            baseline_seconds = supervisor.ensure_baseline()
            if baseline_seconds is not None:
                print(f"Baseline measurement took {baseline_seconds:.0f}s including server startup.", flush=True)
            if args.plot:
                write_progress(db, goal, root / ".pareto" / "reports" / "progress.html", target_speedup=args.target_speedup)
        baseline = next((row for row in db.candidates() if row.id == "candidate-0000"), None)
        target = (baseline.vector[0] * args.target_speedup
                  if args.target_speedup and baseline and baseline.vector and baseline.vector[0] > 0 else None)
        while True:
            if target and any(row.vector and row.vector[0] >= target for row in db.candidates("frontier")):
                stop_reason = "confirmed speedup target reached"
                break
            if args.max_experiments is not None and completed >= args.max_experiments:
                stop_reason = "experiment limit reached"
                break
            if time.monotonic() >= deadline:
                stop_reason = "time limit reached"
                break
            if agent is not None and baseline_seconds is not None:
                # Screening and confirmation each boot a fresh server. A three-trial
                # baseline is a conservative initial estimate for either evaluation.
                proposal_seconds = goal.step_timeout_sec + 30 + (60 if args.idea_check else 0)
                screen_seconds = supervisor.screen_seconds or baseline_seconds
                confirm_seconds = supervisor.confirm_seconds or baseline_seconds
                trial_seconds = proposal_seconds + max(
                    80 * len(goal.concurrencies), 1.15 * (screen_seconds + confirm_seconds)
                )
                remaining = deadline - time.monotonic()
                if remaining < trial_seconds:
                    print(f"Skipping another trial: {remaining:.0f}s remain and proposal, screening and "
                          f"confirmation are estimated to take {trial_seconds:.0f}s.", flush=True)
                    stop_reason = "insufficient time for another complete trial"
                    break
            started = time.monotonic()
            exp_id = supervisor.step()
            if agent is None:
                print(f"Prepared {exp_id}.")
                print(f"Open {root / '.pareto' / 'worktrees' / exp_id} in your coding agent.")
                print("Read program.md and PROMPT.md.")
                print("Edit target/, commit, and stop. This process will continue when the commit appears.")
                try:
                    _wait_for_commit(root, exp_id, goal.step_timeout_sec, supervisor)
                except KeyboardInterrupt:
                    supervisor.recover()
                    raise
            completed += 1
            if args.plot:
                write_progress(db, goal, root / ".pareto" / "reports" / "progress.html", target_speedup=args.target_speedup)
            print(f"finished {exp_id} in {time.monotonic() - started:.0f}s", flush=True)
        print(write_run_result(db, goal, result_path, stop_reason, completed, target_speedup=args.target_speedup))
        print(f"Run result: {result_path}")
        return 0
    except KeyboardInterrupt:
        print(write_run_result(db, goal, result_path, "run interrupted", completed, target_speedup=args.target_speedup))
        if args.plot:
            write_progress(db, goal, root / ".pareto" / "reports" / "progress.html", target_speedup=args.target_speedup)
        print(f"Run result: {result_path}")
        return 130
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        print(write_run_result(db, goal, result_path, "run failed", completed, target_speedup=args.target_speedup))
        if args.plot:
            write_progress(db, goal, root / ".pareto" / "reports" / "progress.html", target_speedup=args.target_speedup)
        print(f"Run result: {result_path}")
        return 1
    finally:
        db.close()
        if link.provider == "vast":
            print(release_vast(root))


def _attach_vast(root: Path) -> None:
    link = link_from_env()
    if link.provider != "vast":
        return
    session = ensure_vast(root)
    print(session.summary())
    print("pareto-infer gpu down destroys this instance.")


def _gpu(root: Path, args) -> int:
    if args.gpu_cmd == "up":
        session = ensure_vast(root)
        print(session.summary())
        print("pareto-infer gpu down destroys this instance.")
        return 0
    if args.gpu_cmd == "down":
        print(release_vast(root, force=True))
        return 0
    path = root / ".pareto" / "gpu.json"
    if not path.exists():
        instance = (os.environ.get("VAST_INSTANCE_ID") or "").strip()
        host = (os.environ.get("PARETO_SSH_HOST") or "").strip()
        print(f"instance={instance or 'none'} host={host or 'none'}")
        return 0
    record = json.loads(path.read_text())
    print(
        f"instance={record.get('instance_id')} gpu={record.get('gpu_name')} "
        f"host={record.get('host')}:{record.get('port')} ${float(record.get('dph') or 0):.3f}/hr "
        f"created_by_run={bool(record.get('created'))}"
    )
    return 0


def _wait_for_commit(root: Path, exp_id: str, timeout: int, supervisor: Supervisor) -> None:
    work = root / ".pareto" / "worktrees" / exp_id
    git = GitStore(work)
    row = next(exp for exp in supervisor.db.unfinished() if exp.id == exp_id)
    start = next(cand.commit_sha for cand in supervisor.db.candidates() if cand.id == row.parent_id)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if git.head() != start:
            supervisor.resume_after_commit(exp_id)
            return
        time.sleep(2)
    supervisor.expire(exp_id)


def _source_checkout(root, goal, db, *, requested=False, build=None):
    from pareto_infer.engines.source import source_pin, stage_source

    pin = root / ".pareto" / "engine-source.txt"
    if not requested and not pin.exists():
        if build:
            raise RuntimeError("native builds require --engine-source")
        return None
    engine = goal.baseline_engine
    source = source_pin(engine)
    recipe = root / ".pareto" / "native-build.sh"
    image_file = root / ".pareto" / "engine-image.txt"
    if pin.exists():
        if pin.read_text().strip() != source.revision:
            raise RuntimeError("pinned source revision changed; initialize a fresh run")
        if build and (not recipe.is_file() or build.read_bytes() != recipe.read_bytes()):
            raise RuntimeError("native build recipe changed; initialize a fresh run")
    elif any(candidate.vector for candidate in db.candidates()):
        raise RuntimeError("pinned source requires a fresh baseline; initialize a fresh run")
    checkout = stage_source(root / ".pareto" / "upstream" / source.revision, engine=engine)
    if build and not recipe.is_file():
        recipe.write_bytes(build.read_bytes())
    image = image_file.read_text().strip() if image_file.is_file() else (
        (os.environ.get("VAST_IMAGE") if recipe.is_file() else "") or source.image
    )
    os.environ["VAST_IMAGE"] = image
    image_file.write_text(image + "\n")
    pin.write_text(source.revision + "\n")
    return checkout


def _validate(root: Path, args) -> int:
    from pareto_infer.evaluation.runner import ServingRunner

    goal = load_goal(root / "pareto.yaml")
    db = Database(root / ".pareto" / "state.db")
    link = link_from_env()
    vast_session = False
    try:
        candidate = next((candidate for candidate in db.candidates() if candidate.id == args.candidate), None)
        if candidate is None:
            print(f"no such candidate {args.candidate}")
            return 1
        if args.cmd == "export" and candidate.manifest.get("validation", {}).get("status") == "near_miss":
            print(f"{candidate.id} is a search-only candidate and has not met the deployment gates")
            return 1
        report = root / ".pareto" / "reports" / candidate.id / "holdout.json"
        evidence = json.loads(report.read_text()) if report.is_file() else {}
        if args.cmd == "validate" or not holdout_passed(evidence, candidate, root, goal):
            model_path = goal.model_id
            source_checkout = _source_checkout(root, goal, db)
            if link.provider == "vast":
                vast_session = True
                ensure_vast(root)
                _, model_path = prepare_remote(link_from_env(), goal.model_id, goal.baseline_engine or "vllm",
                                                require_avx=source_checkout is not None and goal.baseline_engine == "sglang")
            runner = ServingRunner(model_path, goal.port, goal.gpus, root, link=resolve_link(link_from_env()),
                                   source_checkout=source_checkout)
            if not validate_candidate(root, goal, db, runner, candidate.id):
                print(f"{candidate.id} failed holdout. See {report}")
                return 1
        if args.cmd == "export":
            write_bundle(root, candidate.id, Path(args.out))
            print(f"wrote {args.out}")
        else:
            print(f"{candidate.id} passed holdout. See {report}")
        return 0
    finally:
        db.close()
        if vast_session:
            print(release_vast(root))


def _report(root: Path, args) -> int:
    state = root / ".pareto" / "state.db"
    if not state.is_file():
        print("Run pareto-infer init first.")
        return 2
    db = Database(state)
    try:
        if args.cmd == "plot":
            speedup = args.target_speedup
            result_path = root / ".pareto" / "reports" / "run-result.json"
            if speedup is None and result_path.is_file():
                result = json.loads(result_path.read_text())
                speedup = result.get("performance_target", {}).get("target_speedup")
            out = write_progress(db, load_goal(root / "pareto.yaml"), args.out, target_speedup=speedup)
            print(out.resolve())
            return 0
        if args.cmd == "frontier":
            for cand in db.candidates("frontier"):
                print(f"{cand.id}\t{cand.engine}\t{cand.vector}\t{cand.git_ref}")
            return 0
        if args.cmd == "history":
            for exp in reversed(db.recent_experiments(100)):
                print(f"{exp.id}\t{exp.state}\t{exp.status or ''}\tparent={exp.parent_id}\t{exp.error[:80]}")
            return 0
        db.export_tsv(root / "results.tsv")
        frontier = db.candidates("frontier")
        from pareto_infer.frontier.dominance import hypervolume, nadir_from_baseline, to_maximization
        from pareto_infer.search.strategy import binding_constraint

        goal = load_goal(root / "pareto.yaml")
        print(f"model {goal.model_id} workload={goal.workload} concurrencies={goal.concurrencies}")
        baseline = next((candidate for candidate in db.candidates() if candidate.id == "candidate-0000"), None)
        if baseline and baseline.vector:
            directions = goal.directions()
            points = [to_maximization(candidate.vector, directions) for candidate in frontier]
            print(f"hypervolume {hypervolume(points, nadir_from_baseline(baseline.vector, directions)):.6g}")
        binding, _ = binding_constraint(db.recent_experiments(15))
        print(f"binding constraint {binding or 'none observed'}")
        print(f"frontier {len(frontier)}")
        for cand in frontier:
            print(f"  {cand.id} {cand.engine} {cand.vector}")
        counts: dict[str, int] = {}
        for exp in db.recent_experiments(1000):
            key = exp.status or exp.state
            counts[key] = counts.get(key, 0) + 1
        print("experiments " + " ".join(f"{key}={value}" for key, value in sorted(counts.items())))
        return 0
    finally:
        db.close()
