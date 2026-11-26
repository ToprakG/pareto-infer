"""Replay recorded Triton decode arguments against two pinned source trees on one GPU."""

import importlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


def tensor_arguments(case):
    import torch

    generator = torch.Generator(device="cuda").manual_seed(0)
    arguments = {}
    for name, desc in case.items():
        if not isinstance(desc, dict):
            arguments[name] = desc
            continue
        buf = torch.empty_strided(desc["shape"], desc["stride"], device="cuda", dtype=getattr(torch, desc["dtype"]))
        if "values" in desc:
            buf.zero_()
            data = torch.tensor(desc["values"], device="cuda", dtype=buf.dtype)
            buf.view(-1)[:data.numel()].copy_(data)
        elif buf.is_floating_point() and name in {"q", "k_buffer", "v_buffer", "sinks"}:
            buf.normal_(generator=generator)
        else:
            buf.zero_()
        arguments[name] = buf
    return arguments


def worker(fixture, output):
    import torch
    function = importlib.import_module("sglang.kernels.ops.attention.decode_attention").decode_attention_fwd
    samples = []
    outputs = []
    for case in json.loads(Path(fixture).read_text()):
        args = tensor_arguments(case)
        function(**args)
        torch.cuda.synchronize()
        times = []
        for _ in range(9):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                function(**args)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / 10)
        outputs.append(args["o"].detach().cpu())
        samples.append(statistics.median(times))
    torch.save((outputs, samples), output)


def compare(parent, candidate, cases):
    import torch
    with tempfile.TemporaryDirectory(prefix="pareto-replay-") as scratch:
        root = Path(scratch)
        fixture = root / "cases.json"
        fixture.write_text(json.dumps(cases))
        rows = []
        for name, path in [("parent", parent), ("candidate", candidate)]:
            out = root / (name + ".pt")
            env = dict(os.environ, PYTHONPATH=path + os.pathsep + os.environ.get("PYTHONPATH", ""))
            subprocess.run([sys.executable, __file__, str(fixture), str(out)], check=True, env=env)
            rows.append(torch.load(out, weights_only=True))
        (expected, before), (actual, after) = rows
        reports = []
        for case, ref, got, a, b in zip(cases, expected, actual, before, after):
            torch.testing.assert_close(got, ref)
            reports.append({"q_shape": case["q"]["shape"], "parent_ms": a, "candidate_ms": b, "speedup": a / b})
        return reports


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        print(json.dumps(compare(sys.argv[2], sys.argv[3], json.load(sys.stdin))))
    else:
        worker(*sys.argv[1:])
