"""Boot one engine, measure it, and always tear the process group down."""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pareto_infer.engines.base import ADAPTERS, load_engine_config
from pareto_infer.evaluation.correctness import QualityResult, judge
from pareto_infer.evaluation.metrics import ConcurrencyStats, RequestRecord, summarize
from pareto_infer.spec import Goal


@dataclass
class TrialResult:
    per_concurrency: dict[int, dict[str, float]]
    quality: QualityResult | None = None
    error: str = ""
    records: dict[int, list[RequestRecord]] = field(default_factory=dict)
    bursts: dict[int, list[RequestRecord]] = field(default_factory=dict)


@dataclass
class EvalResult:
    status: str
    error: str = ""
    trials: list[TrialResult] = field(default_factory=list)
    retryable_startup: bool = False
    measurement_seconds: float | None = None
    startup_seconds: float | None = None
    source_seconds: float | None = None

    @property
    def quality_ok(self) -> bool:
        if not self.trials or self.trials[0].quality is None:
            return False
        return self.trials[0].quality.ok


class ServingRunner:
    def __init__(self, model_path: str, port: int, gpus: list[int], root: Path, link=None, *, deadline=None,
                 source_checkout: str | None = None):
        self.model_path = model_path
        self.port = port
        self.gpus = gpus
        self.root = root
        self.link = link
        self.deadline = deadline
        self.source_checkout = source_checkout

    def screen(self, worktree: Path, goal: Goal) -> EvalResult:
        return self._evaluate(worktree, goal, trials=1, prompt_limit=goal.quality_prompts)

    def repeat_trace(self, worktree, goal, trace):
        return self._evaluate(worktree, goal, trials=1, prompt_limit=goal.quality_prompts, trace=trace)

    def confirm(self, worktree: Path, goal: Goal) -> EvalResult:
        return self._evaluate(worktree, goal, trials=3, prompt_limit=goal.quality_prompts)

    def baseline(self, worktree: Path, goal: Goal, *, holdout: bool = False) -> EvalResult:
        def measure():
            started = time.monotonic()
            result = self._evaluate(worktree, goal, trials=3, prompt_limit=goal.quality_prompts,
                                    holdout=holdout, capture_baseline=True)
            result.measurement_seconds = time.monotonic() - started
            return result

        started = time.monotonic()
        result = measure()
        now = time.monotonic()
        retry_fits = self.deadline is None or self.deadline - now > max(60, now - started)
        if result.retryable_startup and retry_fits:
            log = worktree / ".pareto-server.log"
            if log.exists():
                log.replace(worktree / ".pareto-server-first-start.log")
            print("Retrying baseline startup on the same host with the cached checkpoint.", flush=True)
            retry = measure()
            if retry.status != "measured":
                retry.error = f"First startup: {result.error}\nRetry: {retry.error}"
            return retry
        return result

    def holdout(self, worktree: Path, goal: Goal) -> EvalResult:
        return self._evaluate(worktree, goal, trials=3, prompt_limit=goal.quality_prompts, holdout=True)

    def _evaluate(self, worktree: Path, goal: Goal, trials: int, prompt_limit: int, holdout: bool = False, capture_baseline: bool = False, capture_dir=None, trace=None) -> EvalResult:
        try:
            config = load_engine_config(worktree)
        except (OSError, ValueError, FileNotFoundError) as exc:
            return EvalResult("crash", str(exc))
        engine = str(config["engine"])
        adapter = ADAPTERS.get(engine)
        if adapter is None:
            return EvalResult("crash", f"no launcher for engine {engine}")
        try:
            command = adapter.command(self.model_path, config, self.port, self.gpus)
        except FileNotFoundError as exc:
            return EvalResult("crash", str(exc))
        log_path = worktree / ".pareto-server.log"
        log_handle = log_path.open("w")
        link = None
        proc = None
        remote_lease = None
        healthy = False
        try:
            from pareto_infer.gpu import link_from_env, resolve_link

            link = self.link if self.link is not None else resolve_link(link_from_env())
            env = adapter.environment(config, self.gpus)
            if link.devices:
                env["CUDA_VISIBLE_DEVICES"] = link.devices
            source_path = ""
            source_seconds = None
            patch_file = worktree / "target/engine.patch"
            if self.source_checkout is not None:
                from pareto_infer.engines.source import source_pin, stage_source

                started = time.monotonic()
                pin = source_pin(engine)
                cache = (Path("/var/tmp/pareto-engine") / pin.revision if link.remote
                         else Path(self.source_checkout).parent)
                patch = patch_file.read_text() if patch_file.is_file() else ""
                build = self.root / ".pareto" / "native-build.sh"
                remaining = 1200 if self.deadline is None else min(1200, self.deadline - time.monotonic())
                source_path = stage_source(
                    cache, engine=engine, link=link, patch=patch, runtime=True,
                    recipe=build.read_text() if build.is_file() else "",
                    timeout=max(1, int(remaining)),
                )
                source_seconds = time.monotonic() - started
                if not link.remote:
                    env["PYTHONPATH"] = source_path + os.pathsep + env.get("PYTHONPATH", "")
            elif patch_file.is_file():
                return EvalResult("crash", "engine.patch requires a pinned source run")
            if capture_dir:
                source_path = capture_dir + os.pathsep + source_path
                env["PYTHONPATH"] = source_path + os.pathsep + env.get("PYTHONPATH", "")
                command.extend(["--cuda-graph-backend-decode", "disabled"])
            local_port = self.port
            tunnel = None
            if link.remote and not link.api_base:
                if self.source_checkout is not None:
                    with socket.socket() as listener:
                        listener.bind(("127.0.0.1", 0))
                        local_port = listener.getsockname()[1]
                    tunnel = (local_port, self.port)
                else:
                    tunnel = self.port
            if link.remote:
                remote_lease = f"/tmp/pareto-infer-server-{uuid.uuid4().hex}.pid"
            started = time.monotonic()
            proc = link.popen(
                command, tunnel_port=tunnel, cwd=worktree, env=env, log=log_handle,
                remote_lease=remote_lease, source_path=source_path,
            )
            base = link.api_base or f"http://127.0.0.1:{local_port}"
            health_s = 75 * max(1, int(config.get("tensor_parallel") or 1))
            if link.remote:
                health_s = max(health_s, 1800 if "glm-5.3-flash" in self.model_path.lower() else 900)
            if self.deadline is not None:
                health_s = min(health_s, max(0, self.deadline - time.monotonic()))
            wait_for_health(self.port, timeout_s=health_s, base_url=base, process=proc)
            healthy = True
            startup_seconds = time.monotonic() - started
            if source_seconds is not None:
                print(f"Engine source ready in {source_seconds:.1f}s, server healthy in {startup_seconds:.1f}s.", flush=True)
            prompts = _load_prompts(self.root, holdout)
            if capture_dir:
                from pareto_infer.evaluation.host_worker import diagnostic_batch
                link.run(["touch", capture_dir + "/armed"], timeout=10).check_returncode()
                diagnostic_batch(link, self.port, prompts, max(goal.concurrencies), goal.new_tokens or 128)
                return EvalResult("measured", "")
            baseline_name = "holdout-logits.json" if holdout else "logits-v2.json"
            results: list[TrialResult] = []
            # Probe a fresh server before throughput traffic changes its prefix cache.
            quality = _quality(
                self.root, self.port, prompts[:prompt_limit], goal, base_url=base,
                baseline_name=baseline_name, capture=capture_baseline,
            )
            if not quality.ok:
                return EvalResult("failed_quality", quality.reason, [TrialResult({}, quality)])
            for _ in range(trials):
                per: dict[int, dict[str, float]] = {}
                records = {}
                bursts = {}
                for conc in goal.concurrencies:
                    from pareto_infer.evaluation import host_worker

                    stats, extra, closed_loop_busy = host_worker.run(
                        link, port=self.port, prompts=prompts, concurrency=conc,
                        window_s=60.0 if holdout else 40.0, max_tokens=goal.new_tokens or 128,
                        constraints=asdict(goal.constraints), gpus=self.gpus, burst=trials > 1,
                        base_url=None if link.remote else base, trace=trace[conc] if trace else None,
                    )
                    if extra:
                        bursts[conc] = extra
                    per[conc] = stats.as_dict()
                    if closed_loop_busy:
                        per[conc]["gpu_busy_mean_pct"] = sum(closed_loop_busy) / len(closed_loop_busy)
                    records[conc] = stats.records
                    evidence = stats.records + bursts.get(conc, [])
                    if not any(record.in_window and record.ok for record in stats.records) or any(
                        not record.ok for record in evidence
                    ):
                        results.append(TrialResult(per, quality, records=records, bursts=bursts))
                        first_error = next((record.error for record in evidence if record.error), "")
                        detail = f": {first_error}" if first_error else ""
                        return EvalResult("crash", f"incomplete or failed requests at concurrency {conc}{detail}", results)
                results.append(TrialResult(per, quality, records=records, bursts=bursts))
            if engine == "sglang" and trials > 1 and not holdout and self.source_checkout:
                destination = (self.root / ".pareto" / "baseline" if capture_baseline else
                               self.root / ".pareto" / "experiments" / worktree.name)
                _profile_baseline(destination, base, self.port, link, prompts, goal)
                _scheduler_samples(log_path, destination)
            return EvalResult("measured", "", results, startup_seconds=startup_seconds, source_seconds=source_seconds)
        except Exception as exc:
            tail = log_path.read_text()[-1500:] if log_path.exists() else ""
            retryable = link is not None and link.remote and not healthy and (
                isinstance(exc, TimeoutError)
                or (proc is not None and proc.returncode == 255)
            )
            return EvalResult("crash", f"{exc}\n{tail}".strip(), retryable_startup=retryable)
        finally:
            try:
                if proc is not None and remote_lease is not None:
                    try:
                        link.stop_server(remote_lease)
                    except (RuntimeError, subprocess.TimeoutExpired):
                        if healthy:
                            raise
                        # Confirm the old lease is gone before a baseline retry.
                        link.stop_server(remote_lease)
            finally:
                if proc is not None and proc.poll() is None:
                    kill_group(proc)
                log_handle.close()


def _scheduler_samples(log_path, destination):
    """Summarize the engine's own scheduler samples over the serving session."""
    from collections import Counter

    samples = {}
    with log_path.open(errors="replace") as log:
        for line in log:
            match = re.search(r"(Decode|Prefill) batch,", line)
            if not match:
                continue
            phase = samples.setdefault(match[1], {})
            for key, value in re.findall(r"#(running-req|new-seq|queue-req|pending-token): (\d+)", line):
                phase.setdefault(key, Counter())[value] += 1
    (destination / "scheduler-samples.json").write_text(json.dumps(samples, indent=2))


def _profile_baseline(destination, base, port, link, prompts, goal):
    """Collect one unscored request batch after the baseline timings are final."""
    from pareto_infer.search import trace_summary

    directory = f"/tmp/pareto-profile-{uuid.uuid4().hex}"
    destination = destination / "kernel-profile.txt"
    try:
        options = {"output_dir": directory, "activities": ["CPU", "GPU"], "with_stack": False,
                   "record_shapes": False, "detailed_annotations": True}
        request = urllib.request.Request(base + "/start_profile", json.dumps(options).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=20):
            pass
        try:
            from pareto_infer.evaluation.host_worker import diagnostic_batch
            diagnostic_batch(link, port, prompts, max(goal.concurrencies), goal.new_tokens or 128)
        finally:
            with urllib.request.urlopen(base + "/stop_profile", timeout=60):
                pass
        script = Path(trace_summary.__file__).read_text()
        result = link.run(["python3", "-c", script, directory], timeout=60)
        if result.returncode:
            raise RuntimeError(result.stderr[-500:])
        summary = result.stdout
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        summary = f"Kernel profile unavailable: {exc}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(summary)


def wait_for_health(port: int, timeout_s: float, base_url: str | None = None, *, process=None) -> None:
    deadline = time.monotonic() + timeout_s
    root = (base_url or f"http://127.0.0.1:{port}").rstrip("/")
    url = f"{root}/health"
    last = "no response"
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"server exited before becoming healthy (exit {process.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status < 500:
                    return
        except Exception as exc:
            last = str(exc)
            time.sleep(1)
    raise TimeoutError(f"server on port {port} did not become healthy: {last}")


def warm_up(port, prompts, *, concurrency, base_url):
    """Prime each prompt once before opening the timed measurement window."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        responses = pool.map(lambda prompt: _chat(port, prompt, 1, base_url), prompts)
        return all(response.ok for response in responses)


def closed_loop(port, prompts, *, concurrency, window_s, max_tokens, constraints, base_url: str | None = None) -> ConcurrencyStats:
    """Fixed-window closed loop. Stops sending when the window ends."""
    import concurrent.futures

    start = time.perf_counter()
    deadline = start + window_s
    records: list[RequestRecord] = []
    index = 0
    failed = False

    def one(prompt_index, offset):
        record = _chat(port, prompts[prompt_index], max_tokens, base_url=base_url, deadline=deadline)
        record.prompt_index = prompt_index
        record.offered_at_s = offset
        return record

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        inflight = set()
        while time.perf_counter() < deadline or inflight:
            while not failed and len(inflight) < concurrency and time.perf_counter() < deadline:
                prompt_index = index % len(prompts)
                index += 1
                inflight.add(pool.submit(one, prompt_index, time.perf_counter() - start))
            if not inflight:
                break
            done, inflight = concurrent.futures.wait(
                inflight, timeout=0.2, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                record = future.result()
                record.in_window = record.finished_at <= deadline
                records.append(record)
                failed = failed or not record.ok
    return summarize(records, concurrency=concurrency, window_s=window_s, constraints=constraints)


def open_loop(port, prompts, *, rate, concurrency, max_tokens, base_url):
    """Offer a fixed-rate burst based on the preceding closed-loop request rate."""
    from concurrent.futures import ThreadPoolExecutor

    if rate <= 0:
        return []
    count = max(1, min(concurrency * 4, int(rate * 5)))
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency * 4) as pool:
        futures = []
        for index in range(count):
            time.sleep(max(0, started + index / rate - time.monotonic()))
            futures.append(pool.submit(_chat, port, prompts[index % len(prompts)], max_tokens, base_url))
        return [future.result() for future in futures]


def kill_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def _chat(port: int, prompt: str, max_tokens: int, base_url: str | None = None, *, deadline: float | None = None) -> RequestRecord:
    body = json.dumps(
        {
            "model": "default",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True, **({"continuous_usage_stats": True} if deadline is not None else {})},
            "ignore_eos": True,
        }
    ).encode()
    root = (base_url or f"http://127.0.0.1:{port}").rstrip("/")
    request = urllib.request.Request(
        f"{root}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    arrivals = []
    tokens = 0
    has_chunk_usage = False
    counted = 0
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            for line in response:
                arrived = time.perf_counter()
                if arrived - started > 90:
                    raise TimeoutError("stream exceeded 90 seconds")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                payload = json.loads(data)
                if payload.get("error"):
                    break
                choices = payload.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if any(delta.get(key) for key in ("content", "reasoning_content")):
                        arrivals.append(arrived)
                if payload.get("usage"):
                    tokens = int(payload["usage"].get("completion_tokens") or 0)
                    if choices and tokens:
                        has_chunk_usage = True
                    if deadline is not None and arrived <= deadline:
                        counted = tokens
    except (OSError, ValueError) as exc:
        from pareto_infer.gpu import redact

        return RequestRecord(0.0, [], 0, False, finished_at=time.perf_counter(), error=redact(str(exc))[:300])
    # SSE chunks may contain multiple tokens. Apportion final usage by observed
    # content chunks when the server only reports usage at stream end.
    window_tokens = None
    if deadline is not None and arrivals:
        window_tokens = counted if has_chunk_usage else tokens * sum(t <= deadline for t in arrivals) / len(arrivals)
    return RequestRecord(
        (arrivals[0] - started) * 1000 if arrivals else 0.0,
        [(right - left) * 1000 for left, right in zip(arrivals, arrivals[1:])],
        tokens,
        bool(arrivals) and tokens == max_tokens and (max_tokens == 1 or len(arrivals) > 1),
        finished_at=time.perf_counter(), window_tokens=window_tokens,
    )


class VramSampler:
    def __init__(self, link, gpus, *, required):
        self.link = link
        self.gpus = gpus
        self.required = required
        self.peak = 0.0
        self.utilization = []
        self.error = None
        self.stop = threading.Event()

    def _sample(self):
        command = ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
        if self.gpus:
            command.extend(["-i", ",".join(map(str, self.gpus))])
        try:
            result = self.link.run(command, timeout=5)
            if result.returncode or not result.stdout.strip():
                raise RuntimeError("nvidia-smi returned no usable VRAM measurements")
            for line in result.stdout.splitlines():
                memory, _, busy = line.partition(",")
                self.peak = max(self.peak, float(memory) / 1024)
                if busy.strip().isdigit():
                    self.utilization.append(int(busy))
        except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.TimeoutExpired) as exc:
            self.error = exc

    def _poll(self):
        while not self.stop.wait(0.5):
            self._sample()

    def __enter__(self):
        self._sample()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        if exc is None and self.error and self.required:
            raise RuntimeError(f"could not measure VRAM: {self.error}")


def _quality(root: Path, port: int, prompts: list[str], goal: Goal, base_url: str | None = None, *, baseline_name: str, capture: bool) -> QualityResult:
    ids: list[list[str]] = []
    logprobs: list[list[dict[str, float]]] = []
    for prompt in prompts[: goal.quality_prompts]:
        record_ids, record_lp = _completion_tokens(port, prompt, min(32, goal.new_tokens or 32), base_url=base_url)
        ids.append(record_ids)
        logprobs.append(record_lp)
    baseline_path = root / ".pareto" / "baseline" / baseline_name
    if any(not row or len(row) != len(steps) or not all(steps) for row, steps in zip(ids, logprobs)):
        return QualityResult(0.0, float("inf"), len(ids), False, "missing token or logprob data")
    if capture:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps({"ids": ids, "logprobs": logprobs}))
        return QualityResult(1.0, 0.0, len(ids), True, "baseline captured")
    if not baseline_path.exists():
        return QualityResult(0.0, float("inf"), len(ids), False, "baseline logits have not been captured")
    stored = json.loads(baseline_path.read_text())
    return judge(
        stored["ids"][:len(ids)],
        ids,
        stored["logprobs"][:len(ids)],
        logprobs,
        min_top1=goal.constraints.min_top1_match,
        max_kl=goal.constraints.max_kl_div,
    )


def _completion_tokens(port: int, prompt: str, max_tokens: int, base_url: str | None = None) -> tuple[list[str], list[dict[str, float]]]:
    body = json.dumps(
        {
            "model": "default",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "logprobs": 5,
        }
    ).encode()
    root = (base_url or f"http://127.0.0.1:{port}").rstrip("/")
    request = urllib.request.Request(
        f"{root}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode())
    except Exception:
        return [], []
    choice = (payload.get("choices") or [{}])[0]
    logprobs = choice.get("logprobs") or {}
    tokens = [str(token) for token in logprobs.get("tokens") or []]
    rows = logprobs.get("top_logprobs") or []
    parsed = [{str(key): float(value) for key, value in row.items() if isinstance(value, (float, int))} if isinstance(row, dict) else {} for row in rows]
    return tokens, parsed


def _load_prompts(root: Path, holdout: bool) -> list[str]:
    name = "holdout.jsonl" if holdout else "workload.jsonl"
    path = root / ".pareto" / "workloads" / name
    prompts = []
    for line in path.read_text().splitlines():
        if line.strip():
            prompts.append(json.loads(line)["prompt"])
    if not prompts:
        raise ValueError(f"frozen workload is empty: {path}")
    return prompts
