"""Run the load generator beside the serving process, using the controller's code."""

import base64
import io
import json
import zipfile
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from pareto_infer.evaluation.metrics import ConcurrencyStats, RequestRecord
from pareto_infer.gpu import GpuLink
from pareto_infer.spec import Constraints


@lru_cache(maxsize=1)
def package():
    root = Path(__file__).resolve().parents[2]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((root / "pareto_infer").rglob("*.py")):
            archive.write(path, path.relative_to(root))
    return base64.b64encode(buffer.getvalue()).decode()


_BOOT = """
import base64, json, sys, tempfile
payload = json.load(sys.stdin)
with tempfile.NamedTemporaryFile(suffix=".zip") as bundle:
    bundle.write(base64.b64decode(payload.pop("package")))
    bundle.flush()
    sys.path.insert(0, bundle.name)
    from pareto_infer.evaluation.host_worker import measure, batch
    fn = batch if payload.pop("diagnostic", False) else measure
    print(json.dumps(fn(**payload)))
"""


def measure(port, prompts, concurrency, window_s, max_tokens, constraints, gpus, burst, base_url=None, trace=None):
    from pareto_infer.evaluation.runner import VramSampler, closed_loop, open_loop, warm_up

    base_url = base_url or f"http://127.0.0.1:{port}"
    limits = Constraints(**constraints)
    if not warm_up(port, prompts, concurrency=concurrency, base_url=base_url):
        raise RuntimeError(f"warm-up failed at concurrency {concurrency}")
    with VramSampler(GpuLink("local", "", 0, "", "", "", "", []), gpus, required=limits.max_vram_gb is not None) as sampler:
        if trace is None:
            stats = closed_loop(port, prompts, concurrency=concurrency, window_s=window_s,
                                max_tokens=max_tokens, constraints=limits, base_url=base_url)
        else:
            stats = fixed_trace(port, prompts, concurrency, window_s, max_tokens, limits, base_url, trace)
        busy = list(sampler.utilization)
        extra = []
        if burst and stats.requests and all(r.ok for r in stats.records):
            rate = sum(r.in_window and r.ok for r in stats.records) / window_s
            extra = open_loop(port, prompts, concurrency=concurrency, rate=rate,
                              max_tokens=max_tokens, base_url=base_url)
    stats.vram_gb = sampler.peak
    return {"stats": asdict(stats), "bursts": [asdict(r) for r in extra], "busy": busy}


def run(link, **payload):
    if link.remote:
        response = link.run(["python3", "-c", _BOOT],
                            input_text=json.dumps(dict(payload, package=package())), timeout=600)
        if response.returncode:
            raise RuntimeError(f"GPU-host load generator failed: {response.stderr[-1200:]}")
        result = json.loads(response.stdout)
    else:
        result = measure(**payload)
    stats = result["stats"]
    stats["records"] = [RequestRecord(**r) for r in stats["records"]]
    return ConcurrencyStats(**stats), [RequestRecord(**r) for r in result["bursts"]], result["busy"]

def batch(port, prompts, concurrency, max_tokens):
    from concurrent.futures import ThreadPoolExecutor
    from pareto_infer.evaluation.runner import _chat

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        requests = pool.map(lambda i: _chat(port, prompts[i % len(prompts)], max_tokens), range(concurrency))
        if not all(r.ok for r in requests):
            raise RuntimeError("diagnostic request failed")


def diagnostic_batch(link, port, prompts, concurrency, max_tokens):
    if not link.remote:
        return batch(port, prompts, concurrency, max_tokens)
    payload = dict(port=port, prompts=prompts, concurrency=concurrency, max_tokens=max_tokens,
                   diagnostic=True, package=package())
    link.run(["python3", "-c", _BOOT], input_text=json.dumps(payload), timeout=150).check_returncode()

def fixed_trace(port, prompts, concurrency, window_s, max_tokens, limits, base_url, trace):
    from concurrent.futures import ThreadPoolExecutor
    import time
    from pareto_infer.evaluation.runner import _chat
    from pareto_infer.evaluation.metrics import summarize

    start = time.perf_counter()
    deadline = start + window_s

    def request(index, offset):
        dispatched = time.perf_counter()
        record = _chat(port, prompts[index], max_tokens, base_url=base_url, deadline=deadline)
        record.ttft_ms += max(0, dispatched - start - offset) * 1000
        record.in_window = record.finished_at <= deadline
        record.prompt_index, record.offered_at_s = index, offset
        return record

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = []
        for index, offset in sorted(trace, key=lambda entry: entry[1]):
            time.sleep(max(0, start + offset - time.perf_counter()))
            futures.append(pool.submit(request, index, offset))
        records = [future.result() for future in futures]
    return summarize(records, concurrency=concurrency, window_s=window_s, constraints=limits)
