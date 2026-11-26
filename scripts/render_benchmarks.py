"""Export a public-safe benchmark summary and a GitHub-readable progress chart."""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

from pareto_infer.spec import load_goal
from pareto_infer.storage.database import Database


def summarize(run: Path, gpu: str, engine: str) -> dict:
    goal = load_goal(run / "pareto.yaml")
    store = run / ".pareto"
    runtime_path = store / "runtime.json"
    if runtime_path.is_file():
        runtime = json.loads(runtime_path.read_text())
        if runtime.get("gpus"):
            gpu = ", ".join(runtime["gpus"])
        engine = f"{runtime['engine']} {runtime['engine_version']}"
    baseline_path = store / "baseline" / "measurement.json"
    baseline = json.loads(baseline_path.read_text()) if baseline_path.is_file() else {}
    if baseline.get("status") != "measured":
        raise ValueError(f"{run.name} has no completed baseline")
    db = Database(store / "state.db")
    try:
        candidates = db.candidates()
        rows = db.experiments()
        means = db.measurement_means()
    finally:
        db.close()
    objective, = goal.objectives
    concurrency, = objective.concurrencies
    reference = next(item for item in candidates if item.id == "candidate-0000")
    if not reference.vector:
        raise ValueError(f"{run.name} has no baseline objective")
    names = ("ttft_p99_ms", "itl_p99_ms", "output_tok_s", "goodput_tok_s", "vram_gb")

    def evidence(result):
        return [
            {name: round(trial["per_concurrency"][str(concurrency)][name], 3) for name in names}
            for trial in result["trials"] if str(concurrency) in trial["per_concurrency"]
        ]

    attempts = []
    for row in rows:
        screen_path = store / "experiments" / row.id / "screen.json"
        screen = json.loads(screen_path.read_text()) if screen_path.is_file() else {}
        retained = next((item for item in candidates if item.experiment_id == row.id), None)
        confirm_path = store / "experiments" / row.id / "confirm.json"
        confirmed = json.loads(confirm_path.read_text()) if confirm_path.is_file() else {}
        validation = retained.manifest.get("validation", {}) if retained else {}
        attempts.append({
            "experiment": row.id,
            "status": row.status or row.state,
            "change": row.hypothesis.get("change"),
            "screen": means.get((row.id, "screen", concurrency, objective.metric)),
            "confirmation_mean": means.get((row.id, "confirm", concurrency, objective.metric)),
            "conservative": retained.vector[0] if retained and retained.vector else None,
            "screen_trials": evidence(screen) if screen else [],
            "confirmation_trials": evidence(confirmed) if confirmed else [],
            "gate_detail": (row.slack or validation.get("reason")) if row.status in {"failed_slo", "discarded", "uncertain", "near_miss"} else None,
        })

    return {
        "model": goal.model_id,
        "gpu": gpu,
        "engine": engine,
        "workload": goal.workload,
        "concurrency": concurrency,
        "generation_tokens": goal.new_tokens,
        "objective": objective.metric,
        "direction": objective.direction,
        "ttft_p99_ms_limit": goal.constraints.ttft_p99_ms,
        "itl_p99_ms_limit": goal.constraints.itl_p99_ms,
        "baseline": reference.vector[0],
        "baseline_feasible": reference.feasible,
        "baseline_trials": evidence(baseline),
        "attempts": attempts,
    }


def chart(runs: list[dict]) -> str:
    width, row_height = 960, 220
    height = 76 + len(runs) * row_height + 34
    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" rx="17" fill="#0b1825"/>',
        '<style>text{font-family:system-ui,sans-serif;fill:#e8f0f5}.muted{fill:#a7bdcd;font-size:13px}</style>',
        '<text x="32" y="35" font-size="25" font-weight="700">Serving rate by experiment</text>',
        '<text x="32" y="60" class="muted">Each model uses its own baseline · all points are measured</text>',
    ]
    for panel, run in enumerate(runs):
        top = 80 + row_height * panel
        base = max(0, run["baseline"])
        normalize = base > 0
        scale = base if normalize else 1.0
        reference = base / scale
        attempts = run["attempts"]
        points = [(0, reference, "baseline")]
        for index, attempt in enumerate(attempts, 1):
            if attempt["screen"] is not None:
                points.append((index, attempt["screen"] / scale, attempt["status"]))
            if attempt["conservative"] is not None:
                label = "accepted" if attempt["status"] == "kept" else attempt["status"]
                points.append((index, attempt["conservative"] / scale, label))
        values = [point[1] for point in points]
        if normalize:
            low = max(0.0, min(0.90, min(values) - 0.025))
            high = max(1.10, max(values) + 0.025, 1.0 + 0.22 * (1.0 - low))
        else:
            low, high = 0.0, max(1.0, max(values) * 1.1)

        def x(index):
            return 92 + 828 * index / max(1, len(attempts))

        def y(value):
            return top + 164 - 110 * (value - low) / (high - low)

        title = escape(run["model"].split("/")[-1])
        metric = "goodput" if run["objective"] == "goodput_tok_s" else "output throughput"
        context = escape(f"{run['gpu']} · {run['engine']} · concurrency {run['concurrency']} · {metric}")
        items.extend([
            f'<text x="32" y="{top+18}" font-size="18" font-weight="650">{title}</text>',
            f'<text x="32" y="{top+40}" class="muted">{context}</text>',
        ])
        for value in sorted({low, reference, high}):
            dashed = ' stroke-dasharray="5 5"' if value == reference else ""
            tick = f"{value:.2f}×" if normalize else f"{value:.0f} tok/s"
            items.append(f'<path d="M92 {y(value):.1f}H920" stroke="#365067"{dashed}/>')
            items.append(f'<text x="80" y="{y(value)+4:.1f}" text-anchor="end" class="muted">{tick}</text>')
        best = reference if run["baseline_feasible"] else None
        trend = f"M{x(0):.1f} {y(best):.1f}" if best is not None else ""
        for index, attempt in enumerate(attempts, 1):
            value = attempt["conservative"]
            if best is not None:
                trend += f"H{x(index):.1f}"
            if attempt["status"] == "kept" and value is not None:
                value /= scale
                if best is None:
                    trend = f"M{x(index):.1f} {y(value):.1f}"
                    best = value
                elif value > best:
                    best = value
                    trend += f"V{y(best):.1f}"
            items.append(f'<text x="{x(index):.1f}" y="{top+186}" text-anchor="middle" class="muted">{index}</text>')
        items.append(f'<text x="{x(0):.1f}" y="{top+186}" text-anchor="middle" class="muted">0</text>')
        if trend:
            items.append(f'<path d="{trend}" fill="none" stroke="#41dbbc" stroke-width="3"/>')
        for index, value, status in points:
            color = {"accepted": "#41dbbc", "baseline": "#f0f6ff", "uncertain": "#f6c86e",
                     "near_miss": "#c6a5ff", "failed_slo": "#ff9b88"}.get(status, "#80a7bf")
            label = f"{value:.3f}×" if normalize else f"{value:.1f} tok/s"
            items.append(f'<circle cx="{x(index):.1f}" cy="{y(value):.1f}" r="5" fill="{color}"><title>{escape(status)} · {label}</title></circle>')
        if best is None:
            label = "No feasible point confirmed"
        elif run["baseline_feasible"] and best == reference:
            label = "Baseline retained"
        elif normalize:
            label = f"{(best-1)*100:+.1f}% best confirmed"
        else:
            label = f"{best:.1f} tok/s best confirmed"
        items.append(f'<text x="920" y="{top+22}" text-anchor="end" font-size="18">{label}</text>')
    items.append(f'<text x="32" y="{height-22}" class="muted">0 baseline  ·  blue screening  ·  coral latency miss  ·  amber uncertain  ·  lavender search progress  ·  teal best confirmed</text>')
    return "\n".join(items + ["</svg>"]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--run", action="append", nargs=3, metavar=("DIRECTORY", "GPU", "ENGINE"))
    inputs.add_argument("--from-json", type=Path, help="Regenerate the graph from published results.")
    parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    if args.from_json:
        runs = json.loads(args.from_json.read_text())
    else:
        runs = [summarize(Path(path), gpu, engine) for path, gpu, engine in args.run]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
    (args.out / "progress.svg").write_text(chart(runs))


if __name__ == "__main__":
    main()
