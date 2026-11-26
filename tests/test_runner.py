from pathlib import Path
import io
import json

from pareto_infer.evaluation import runner
from pareto_infer.spec import Goal

from test_supervisor import _repo


def test_stream_measures_first_content_and_interarrival(monkeypatch):
    def event(payload):
        return b"data: " + json.dumps(payload).encode() + b"\n"

    response = io.BytesIO(
        event({"choices": [{"delta": {"role": "assistant"}}]})
        + event({"choices": [{"delta": {"content": "a"}}]})
        + event({"choices": [{"delta": {"content": "b"}}]})
        + event({"usage": {"completion_tokens": 2}})
        + b"data: [DONE]\n"
    )

    def open_request(request, timeout):
        assert json.loads(request.data)["stream"] is True
        return response

    times = iter([1, 1.01, 1.125, 1.25, 1.26, 1.27, 1.28])
    monkeypatch.setattr(runner.urllib.request, "urlopen", open_request)
    monkeypatch.setattr(runner.time, "perf_counter", lambda: next(times))

    record = runner._chat(8000, "test", max_tokens=2, deadline=1.2)

    assert record.ok
    assert record.credited_tokens() == 1
    assert record.ttft_ms == 125
    assert record.itl_ms == [125]
    assert record.output_tokens == 2


def test_proposal_cannot_create_quality_baseline(tmp_path, monkeypatch):
    goal: Goal = _repo(tmp_path)
    monkeypatch.setattr(runner, "_completion_tokens", lambda *args, **kwargs: (["a"], [{"a": -0.01}]))

    result = runner._quality(
        tmp_path, 8000, ["prompt"], goal, baseline_name="logits-v2.json", capture=False
    )

    assert not result.ok
    assert not (tmp_path / ".pareto" / "baseline" / "logits-v2.json").exists()


def test_warm_up_sends_each_prompt_once_without_timing_it(monkeypatch):
    from pareto_infer.evaluation import runner
    from pareto_infer.evaluation.metrics import RequestRecord

    sent = []

    def propose(port, prompt, max_tokens, base_url):
        sent.append((prompt, max_tokens))
        return RequestRecord(1.0, [], 1, True)

    monkeypatch.setattr(runner, "_chat", propose)
    assert runner.warm_up(8000, ["one", "two", "three"], concurrency=2, base_url=None)
    assert sorted(sent) == [("one", 1), ("three", 1), ("two", 1)]


def test_sglang_uses_the_model_alias_requested_by_the_benchmark():
    from pareto_infer.engines.base import ADAPTERS

    command = ADAPTERS["sglang"].command("/snapshot", {"args": {"max_running_requests": 48}}, 8000, [0])
    assert command[command.index("--served-model-name") + 1] == "default"
    assert command[command.index("--model-path") + 1] == "/snapshot"
    assert command[command.index("--max-running-requests") + 1] == "48"


def test_failed_server_stops_closed_loop_submission(monkeypatch):
    from pareto_infer.evaluation import runner
    from pareto_infer.evaluation.metrics import RequestRecord
    from pareto_infer.spec import Constraints

    monkeypatch.setattr(runner, "_chat", lambda *args, **kwargs: RequestRecord(0, [], 0, False))
    stats = runner.closed_loop(
        8000, ["test"], concurrency=4, window_s=20, max_tokens=1, constraints=Constraints(),
    )
    assert len(stats.records) == 4
    assert stats.requests == 0


def test_glm_flash_tp2_uses_pinned_sglang_profile():
    import yaml

    from pareto_infer.engines.base import ADAPTERS
    from pareto_infer.templates import GLM_FLASH_MODEL, engine_config

    config = yaml.safe_load(engine_config("sglang", 2, "bfloat16", model_id=GLM_FLASH_MODEL))
    command = ADAPTERS["sglang"].command(f"/cache/models--{GLM_FLASH_MODEL.replace('/', '--')}/snapshot", config, 8000, [0, 1])
    assert command[command.index("--tp") + 1] == "2"
    assert command[command.index("--quantization") + 1] == "modelopt_mixed"
    assert command[command.index("--max-running-requests") + 1] == "4"
    assert "--disable-shared-experts-fusion" in command


def test_baseline_retries_transient_startup_with_same_checkpoint(tmp_path, monkeypatch):
    goal = _repo(tmp_path)
    serving = runner.ServingRunner("/remote/cache/checkpoint", 8000, [0, 1], tmp_path)
    attempts = []

    def evaluate(worktree, goal, **options):
        attempts.append((worktree, serving.model_path))
        if len(attempts) == 1:
            (worktree / ".pareto-server.log").write_text("SSH connection dropped")
            return runner.EvalResult("crash", "SSH connection dropped", retryable_startup=True)
        return runner.EvalResult("measured")

    monkeypatch.setattr(serving, "_evaluate", evaluate)
    assert serving.baseline(tmp_path, goal).status == "measured"
    assert attempts == [(tmp_path, serving.model_path)] * 2
    assert (tmp_path / ".pareto-server-first-start.log").read_text() == "SSH connection dropped"


def test_baseline_skips_retry_near_deadline(tmp_path, monkeypatch):
    goal = _repo(tmp_path)
    serving = runner.ServingRunner(
        "/remote/cache/checkpoint", 8000, [0, 1], tmp_path, deadline=runner.time.monotonic() + 5,
    )
    attempts = []

    def evaluate(*args, **kwargs):
        attempts.append(True)
        return runner.EvalResult("crash", "startup timed out", retryable_startup=True)

    monkeypatch.setattr(serving, "_evaluate", evaluate)
    assert serving.baseline(tmp_path, goal).status == "crash"
    assert len(attempts) == 1


def test_partial_multitoken_chunk_uses_reported_usage(monkeypatch):
    chunks = [
        {"choices": [{"delta": {"content": "first chunk"}}], "usage": {"completion_tokens": 3}},
        {"choices": [{"delta": {"content": "last"}}], "usage": {"completion_tokens": 4}},
        {"choices": [], "usage": {"completion_tokens": 4}},
    ]
    response = io.BytesIO(b"".join(b"data: " + json.dumps(chunk).encode() + b"\n" for chunk in chunks))
    monkeypatch.setattr(runner.urllib.request, "urlopen", lambda *a, **kw: response)
    times = iter([0, 1, 3, 4, 5])
    monkeypatch.setattr(runner.time, "perf_counter", lambda: next(times))
    record = runner._chat(8000, "hello", 4, deadline=2)
    assert record.ok and record.credited_tokens() == 3


def test_trace_summary_counts_only_device_kernels(tmp_path):
    from pareto_infer.search.trace_summary import summarize

    events = [{"name": "matmul", "cat": "kernel", "ph": "X", "dur": 2000},
              {"name": "matmul", "cat": "kernel", "ph": "X", "dur": 1000},
              {"name": "attention", "cat": "kernel", "ph": "X", "dur": 1000},
              {"name": "driver", "cat": "cuda_runtime", "ph": "X", "dur": 10000}]
    (tmp_path / "trace.json").write_text(json.dumps({"traceEvents": events}))
    assert summarize(tmp_path)[0] == {"kernel": "matmul", "summed_ms": 3, "percent_of_kernel_time": 75}


def test_gpu_host_worker_runs_frozen_arrivals_in_clean_subprocess(tmp_path):
    import json
    import subprocess
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pareto_infer.evaluation.host_worker import run
    from pareto_infer.spec import Constraints
    from dataclasses import asdict

    received = []

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(body["messages"][0]["content"])
            self.send_response(200)
            self.end_headers()
            event = {"choices": [{"delta": {"content": "x"}}], "usage": {"completion_tokens": 1}}
            self.wfile.write(("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode())

        def log_message(self, *args):
            pass

    class IsolatedHost:
        remote = True

        def run(self, command, *, input_text, timeout):
            return subprocess.run([sys.executable, "-I", *command[1:]], cwd=tmp_path, input=input_text,
                                  text=True, capture_output=True, timeout=timeout)

    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            stats, _, _ = run(IsolatedHost(), port=server.server_port, prompts=["a", "b"], concurrency=1,
                              window_s=1, max_tokens=1, constraints=asdict(Constraints()), gpus=[0],
                              burst=False, trace=[[1, 0], [0, 0.02]])
        finally:
            server.shutdown()
            thread.join()
    assert received == ["a", "b", "b", "a"]
    assert stats.output_tok_s == 2
    assert [(r.prompt_index, r.offered_at_s) for r in stats.records] == [(1, 0), (0, 0.02)]


def test_parent_prompt_uses_selected_profile(tmp_path):
    from types import SimpleNamespace
    from pareto_infer.supervisor import Supervisor

    root = tmp_path / ".pareto"
    parent = root / "experiments/exp-0004"
    parent.mkdir(parents=True)
    baseline = root / "baseline"
    baseline.mkdir()
    (baseline / "kernel-profile.txt").write_text("old kernel")
    (parent / "kernel-profile.txt").write_text("current kernel")
    (parent / "confirm.json").write_text('{"trials": []}')
    log = tmp_path / "server.log"
    log.write_text("Decode batch, #running-req: 12, #queue-req: 3\n")
    runner._scheduler_samples(log, parent)
    owner = SimpleNamespace(root=tmp_path, goal=SimpleNamespace(concurrencies=[32]))
    context = "\n".join(Supervisor._timing_context(owner, SimpleNamespace(experiment_id=parent.name)))
    assert "current kernel" in context and "old kernel" not in context
    assert json.loads((parent / "scheduler-samples.json").read_text())["Decode"]["queue-req"] == {"3": 1}


def test_capture_preserves_active_paged_indices_and_layout(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from types import SimpleNamespace
    from pareto_infer.search import decode_replay

    class Tensor:
        dtype = "torch.int32"
        def __init__(self, values, shape=None):
            self.values = values
            self.shape = shape or [len(values)]

        def stride(self):
            return (16, 4, 1) if len(self.shape) == 3 else (1,)

        def numel(self):
            return len(self.values)

        def __getitem__(self, key):
            return Tensor(self.values[key]) if isinstance(key, slice) else SimpleNamespace(item=lambda: self.values[key])

        def tolist(self):
            return self.values

    module_path = Path(decode_replay.__file__).with_name("decode_capture.py")
    spec = importlib.util.spec_from_file_location("isolated_capture", module_path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "meta_path", sys.meta_path.copy())
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "DIRECTORY", tmp_path)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor, cuda=SimpleNamespace(
        is_current_stream_capturing=lambda: False)))
    (tmp_path / "armed").touch()

    @module.instrument
    def attention(q, kv_indptr, kv_indices, page_size=1):
        return 123

    assert attention(Tensor([0, 0], [2, 4, 4]), Tensor([0, 2, 3]), Tensor([8, 4, 6, 99]), 16) == 123
    case = json.loads(next(tmp_path.glob("case-*.json")).read_text())
    assert case["kv_indices"]["values"] == [8, 4, 6]
    assert case["kv_indptr"]["values"] == [0, 2, 3]
    assert case["q"]["stride"] == [16, 4, 1]
    assert case["page_size"] == 16
