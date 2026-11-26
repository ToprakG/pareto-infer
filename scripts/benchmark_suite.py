"""Run a shared-GPU serving-engine benchmark in isolated run directories."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from pareto_infer.agents.command import PRESETS
from pareto_infer.gpu import link_from_env, load_dotenv

REPO = Path(__file__).resolve().parents[1]
MODELS = (
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "Qwen/Qwen2.5-Coder-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
)
GPUS = ("RTX PRO 6000 Max-Q", "RTX PRO 6000 WS", "RTX PRO 6000 S", "RTX 3060", "RTX 3090",
        "RTX 4090", "RTX A6000", "RTX 6000 Ada", "RTX 6000Ada")
TEARDOWN_SECONDS = 180


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", help="Repeat to select the model list.")
    parser.add_argument("--gpu", choices=GPUS, default="RTX 6000 Ada")
    parser.add_argument("--prior-report", type=Path, help="Previous run result to share as a lead for the same model.")
    parser.add_argument("--region", help="Optional Vast geography filter.")
    parser.add_argument("--max-dph", type=float, required=True)
    parser.add_argument("--max-hours", type=float, required=True, help="Wall-clock limit, including provisioning.")
    parser.add_argument("--max-budget", type=float, help="Total dollar budget used to shorten the rental window.")
    parser.add_argument("--transfer-reserve", type=float, default=1.0,
                        help="Dollars reserved for transfer and other fees when using --max-budget.")
    parser.add_argument("--disk-gb", type=int, default=90)
    parser.add_argument("--tmpfs-model-cache", action="store_true",
                        help="Keep one model at a time in /dev/shm on the rented instance.")
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=1)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workload", default="chat-medium")
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--ttft-p99", default="5000ms")
    parser.add_argument("--itl-p99", default="125ms")
    parser.add_argument("--throughput-only", action="store_true", help="Measure throughput for an offline workload without latency gates.")
    parser.add_argument("--engine", choices=("vllm", "sglang", "trtllm"), default="vllm")
    parser.add_argument("--image")
    parser.add_argument("--min-cuda", type=float)
    agents = parser.add_mutually_exclusive_group()
    agents.add_argument("--agent", choices=sorted(PRESETS), help="Use a coding agent for proposals.")
    agents.add_argument("--agent-cmd", help="Custom proposal command. Use {prompt} for the prompt file.")
    parser.add_argument("--engine-source", action="store_true", help="Use pinned engine source for implementation trials.")
    parser.add_argument("--native-build", type=Path, help="Operator recipe used for C++/CUDA candidates.")
    parser.add_argument("--idea-check", help="Operator command that screens a patched source checkout.")
    parser.add_argument("--eager-prefill", action="store_true", help="Disable SGLang prefill CUDA graph capture.")
    parser.add_argument("--target-speedup", type=float)
    parser.add_argument("--max-experiments", type=int, default=3)
    parser.add_argument("--min-trials", type=int, default=1,
                        help="Minimum number of trials to budget for before renting.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.prior_report:
        prior = json.loads(args.prior_report.read_text())["best_confirmed"]
    if not 0 < args.max_dph < float("inf") or not 0 < args.max_hours < float("inf"):
        parser.error("the hourly cap and wall-clock limit must be positive and finite")
    if args.max_budget is not None:
        if not 0 <= args.transfer_reserve < args.max_budget < float("inf"):
            parser.error("the budget must be finite and greater than the non-rental reserve")
        args.max_hours = min(args.max_hours, (args.max_budget - args.transfer_reserve) / args.max_dph)
    if args.concurrency < 1:
        parser.error("concurrency must be positive")
    if args.max_experiments < 1:
        parser.error("experiment limit must be positive")
    if not 1 <= args.min_trials <= args.max_experiments:
        parser.error("minimum trials must be between one and the experiment limit")
    if (args.engine != "vllm" or args.engine_source) and not (args.agent or args.agent_cmd):
        parser.error("this mode requires --agent or --agent-cmd")
    if args.native_build:
        args.native_build = args.native_build.resolve()
        if not args.engine_source or not args.native_build.is_file():
            parser.error("--native-build needs --engine-source and an existing recipe file")
    if args.idea_check and not args.engine_source:
        parser.error("idea checks require --engine-source")
    if args.eager_prefill and args.engine != "sglang":
        parser.error("eager prefill requires SGLang")
    if args.engine_source:
        from pareto_infer.engines.source import source_pin

        pin = source_pin(args.engine)
        if args.image and args.image != pin.image and not args.native_build:
            parser.error(f"pinned source mode requires {pin.image} or an explicit build recipe")
        args.image = args.image or pin.image
    if args.agent and shutil.which(args.agent) is None:
        parser.error(f"agent command {args.agent!r} is unavailable")
    image = args.image or {
        "vllm": "vllm/vllm-openai:v0.8.3", "sglang": "lmsysorg/sglang:v0.5.19-cu129",
        "trtllm": "nvcr.io/nvidia/tensorrt-llm/release:1.2.0",
    }[args.engine]
    min_cuda = args.min_cuda or {"sglang": 12.9, "vllm": 12.8, "trtllm": 13.0}[args.engine]
    models = args.model or MODELS
    large_glm = any("glm-5.3-flash" in model.lower() for model in models)
    large_gemma = any("gemma-4-31b" in model.lower() for model in models)
    # Provisioning and a cold weight download are part of the rental window.
    # GLM's observed cold stage was about an hour, with a ~15-minute baseline.
    provisioning_seconds = 600 if large_glm or large_gemma else 180
    model_seconds = [
        (3000 + 900 + args.min_trials * 2400) if "glm-5.3-flash" in model.lower()
        else (1500 + 600 + args.min_trials * 1500) if "gemma-4-31b" in model.lower()
        else (120 + 180 + args.min_trials * 720)
        for model in models
    ]
    minimum_hours = (provisioning_seconds + sum(model_seconds) + TEARDOWN_SECONDS) / 3600
    print(f"Estimated minimum rental window for {len(models)} model(s) and {args.min_trials} trial(s) each: "
          f"{minimum_hours:.2f}h. Rental cap: {args.max_hours:g}h at up to ${args.max_dph:.2f}/h.", flush=True)
    if args.max_hours < minimum_hours:
        parser.error("rental window is too short for the estimated setup, baseline and search time")
    if args.region:
        os.environ["VAST_GEOLOCATION"] = args.region
    load_dotenv(REPO / ".env")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    owner = out / "rental"
    owner.mkdir()
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(REPO / "src"),
        "PYTHONUNBUFFERED": "1",
        "PARETO_GPU_PROVIDER": "vast",
        "PARETO_GPU_DESTROY": "on-exit",
        "PARETO_SSH_HOST": "",
        "PARETO_API_BASE": "",
        "VAST_INSTANCE_ID": "",
        "VAST_GPU_NAME": args.gpu,
        "VAST_NUM_GPUS": str(args.gpus),
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(args.gpus))),
        "VAST_MAX_DPH": str(args.max_dph),
        "VAST_MIN_CUDA": str(min_cuda),
        "VAST_DISK_GB": str(args.disk_gb),
        "VAST_IMAGE": image,
    })
    remote_cache = "/dev/shm/pareto-infer-suite" if args.tmpfs_model_cache else "/var/tmp/pareto-infer-suite"
    env["PARETO_REMOTE_HF_HOME"] = remote_cache
    if large_glm or large_gemma:
        env["PARETO_VAST_PREFER_DOWNLOAD_SPEED"] = "1"
    deadline = time.monotonic() + args.max_hours * 3600
    work_deadline = deadline - TEARDOWN_SECONDS

    def cli(cwd, *arguments, timeout=None):
        seconds = work_deadline - time.monotonic() if timeout is None else timeout
        if seconds <= 0:
            raise subprocess.TimeoutExpired(arguments, seconds)
        with subprocess.Popen(
            [sys.executable, "-m", "pareto_infer", *arguments], cwd=cwd, env=env, start_new_session=True
        ) as proc:
            try:
                return proc.wait(timeout=seconds)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                raise

    if not env.get("VAST_API_KEY"):
        parser.error("VAST_API_KEY is required")
    failures = []

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        if cli(owner, "gpu", "up"):
            return 1
        attachment = {}
        for line in (owner / ".env").read_text().splitlines():
            key, _, value = line.partition("=")
            if key in {"PARETO_SSH_HOST", "PARETO_SSH_PORT", "VAST_INSTANCE_ID"}:
                attachment[key] = value
        env.update(attachment)
        link = replace(link_from_env(), provider="vast", host=attachment["PARETO_SSH_HOST"],
                       port=int(attachment["PARETO_SSH_PORT"]))
        for index, model in enumerate(models, 1):
            if work_deadline - time.monotonic() < model_seconds[index - 1]:
                print(f"Skipping {model}: the remaining rental window is shorter than its estimated setup and search.", flush=True)
                failures.extend(models[index - 1:])
                break
            directory = out / f"{index:02d}-{model.rsplit('/', 1)[-1]}"
            directory.mkdir()
            print(f"Benchmarking {model} in {directory}", flush=True)
            latency = [] if args.throughput_only else ["--ttft-p99", args.ttft_p99, "--itl-p99", args.itl_p99]
            initialized = cli(directory, "init", "--model", model, "--engine", args.engine,
                              "--tp", str(args.gpus), "--port", str(args.port), "--workload", args.workload,
                              "--concurrency", str(args.concurrency), *latency,
                              *(["--eager-prefill"] if args.eager_prefill else []))
            if initialized:
                failures.append(model)
                continue
            if args.prior_report:
                (directory / ".pareto" / "prior-result.json").write_text(json.dumps(prior, indent=2))
            if args.agent:
                agent_options = ["--agent", args.agent]
            elif args.agent_cmd:
                agent_options = ["--agent-cmd", args.agent_cmd]
            else:
                agent = shlex.join([sys.executable, str(REPO / "scripts" / "smoke_agent.py"), "--suite",
                                    "--throughput" if args.throughput_only else "--goodput"]) + " {prompt}"
                agent_options = ["--agent-cmd", agent]
            remaining = work_deadline - time.monotonic()
            if remaining <= 0:
                failures.append(model)
                break
            target = ["--target-speedup", str(args.target_speedup)] if args.target_speedup else []
            source = ["--engine-source"] if args.engine_source else []
            if args.native_build:
                source.extend(["--native-build", str(args.native_build)])
            idea_check = ["--idea-check", args.idea_check] if args.idea_check else []
            result = cli(directory, "run", "--plot", "--keep-gpu", *agent_options, *target, *source, *idea_check,
                         "--max-experiments", str(args.max_experiments),
                         "--max-hours", str(remaining / 3600))
            if result:
                failures.append(model)
            else:
                report = directory / ".pareto" / "reports" / "run-result.json"
                summary = json.loads(report.read_text())
                if summary["experiments_completed"] < args.min_trials and not summary.get("performance_target", {}).get("met"):
                    failures.append(model)
            if index < len(models) and models[index] != model and work_deadline - time.monotonic() > 20:
                clear_code = "from pathlib import Path; import shutil, sys; path = Path(sys.argv[1]); path.exists() and shutil.rmtree(path)"
                cleared = link.run(["python3", "-c", clear_code, remote_cache])
                if cleared.returncode:
                    raise RuntimeError("could not clear the suite's temporary model cache")
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        print("Benchmark suite stopped. Completed run directories are preserved.", flush=True)
        return 1
    finally:
        if (owner / ".pareto" / "gpu.json").exists():
            if cli(owner, "gpu", "down", timeout=120):
                raise RuntimeError(f"Vast cleanup failed. Rental metadata is in {owner / '.pareto' / 'gpu.json'}")
    if failures:
        print("Incomplete benchmarks: " + ", ".join(failures), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
