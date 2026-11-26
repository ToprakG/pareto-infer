"""Render recorded experiment measurements without a plotting dependency."""

from __future__ import annotations

from html import escape
from itertools import groupby
from math import isfinite
from pathlib import Path

from pareto_infer.spec import Goal
from pareto_infer.storage.database import Database


def write_progress(db: Database, goal: Goal, out: Path, *, target_speedup: float | None = None) -> Path:
    experiments = db.experiments()
    candidates = db.candidates()
    baseline = next((row for row in candidates if row.id == "candidate-0000"), None)
    positions = {row.id: index for index, row in enumerate(experiments, 1)}
    means = db.measurement_means()
    charts = []
    axis = 0
    for objective in goal.objectives:
        for concurrency in objective.concurrencies:
            points = []
            if baseline and baseline.manifest.get("evaluation_digest") and len(baseline.vector) > axis:
                points.append((0, baseline.vector[axis], "Baseline", "baseline"))
            for experiment in experiments:
                for tier in ("screen", "confirm"):
                    key = (experiment.id, tier, concurrency, objective.metric)
                    if key in means:
                        points.append((positions[experiment.id], means[key], experiment.id, tier))
            attempt_status = {row.id: row.status for row in experiments}
            for candidate in candidates:
                if (
                    candidate.experiment_id in positions and len(candidate.vector) > axis
                    and candidate.manifest.get("validation", {}).get("estimate") == "conservative_90"
                ):
                    points.append((
                        positions[candidate.experiment_id], candidate.vector[axis], candidate.id,
                        attempt_status[candidate.experiment_id] or "uncertain",
                    ))
            charts.append(_chart(f"{objective.metric} at concurrency {concurrency}", points, experiments, objective.direction, target_speedup))
            axis += 1

    statuses = "".join(
        f"<tr><td>{escape(row.id)}</td><td>{escape(row.engine or '—')}</td>"
        f"<td>{escape(row.status or row.state)}</td><td>{escape(row.hypothesis.get('change', ''))}</td>"
        f"<td>{escape(row.error or row.slack)}</td></tr>" for row in reversed(experiments)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    page = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pareto Infer progress</title>
<style>
body {{ font: 16px system-ui; color: #142033; background: #f5f7fb; max-width: 1450px; margin: 3rem auto; padding: 0 1rem; }}
section {{ padding: 1rem 1.5rem; background: white; border: 1px solid #dbe2ed; border-radius: 12px; margin: 1rem 0; }}
svg {{ width: 100%; height: auto; }} svg text {{ font: 12px system-ui; fill: #475569; }}
table {{ border-collapse: collapse; width: 100%; }} td,th {{ padding: .55rem; border-bottom: 1px solid #dbe2ed; text-align: left; }}
</style>
<h1>Pareto Infer progress</h1>
<p>{escape(goal.model_id)} · {escape(goal.workload)} · {len(experiments)} experiments</p>
<p>Dashed lines show the baseline and target. Green marks confirmed improvements, gray marks screening, blue marks confirmation means, amber marks uncertainty, purple marks search progress, and red crosses mark failed attempts.</p>
{''.join(charts)}
<h2>Experiments</h2>
<table><thead><tr><th>Experiment</th><th>Engine</th><th>Result</th><th>Change</th><th>Detail</th></tr></thead>
<tbody>{statuses}</tbody></table></html>
'''
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(page)
    temporary.replace(out)
    return out


def _chart(title, points, experiments, direction, speedup):
    points = [point for point in points if isfinite(point[1])]
    heading = f"<section><h2>{escape(title)}</h2>"
    if not points:
        return heading + "<p>No comparable measurements yet. Earlier attempts are listed below.</p></section>"
    baseline = next((value for _, value, _, tier in points if tier == "baseline"), None)
    target = baseline * speedup if baseline and speedup and direction == "max" else None
    values = [value for _, value, _, _ in points]
    if target is not None:
        values.append(target)
    low, high = min(values), max(values)
    pad = max((high - low) * 0.12, abs(high) * 0.03, 0.1)
    low, high = min(0.0, low - pad), high + pad
    last = max(1, len(experiments))
    left, right, top, bottom = 78, 1132, 34, 490

    def x(index):
        return left + (right - left) * index / last

    def y(value):
        return bottom - (bottom - top) * (value - low) / (high - low)

    parts = [f'<svg viewBox="0 0 1160 550" role="img" aria-label="{escape(title, quote=True)}">']
    palette = {"runtime": "#eff6ff", "local": "#faf5ff", "refinement": "#fff8e8", "kernels": "#fceff2"}

    for stage, rows in groupby(enumerate(experiments, 1), key=lambda row: row[1].stage):
        indices = [index for index, _ in rows]
        x1, x2 = x(max(0, indices[0] - 0.5)), x(min(last, indices[-1] + 0.5))
        parts.append(f'<rect x="{x1:.1f}" y="{top}" width="{x2-x1:.1f}" height="{bottom-top}" fill="{palette.get(stage, "#f8fafc")}"/>')
        if x2 - x1 > 68 and stage:
            parts.append(f'<text x="{(x1+x2)/2:.1f}" y="{top+17}" text-anchor="middle" font-weight="650">{escape(stage.title())}</text>')
    for step in range(6):
        value = low + (high - low) * step / 5
        parts.append(f'<path d="M{left} {y(value):.1f}H{right}" stroke="#dce5ef"/><text x="{left-9}" y="{y(value)+4:.1f}" text-anchor="end">{value:.4g}</text>')
    for value, label, color in [(baseline, "Baseline", "#8b80ef"), (target, f"{speedup:g}× target" if speedup else "", "#a85507")]:
        if value is not None:
            parts.append(f'<path d="M{left} {y(value):.1f}H{right}" stroke="{color}" stroke-width="2" stroke-dasharray="7 5"/><text x="{right-8}" y="{y(value)-7:.1f}" text-anchor="end">{label} · {value:,.1f}</text>')
    for tick in sorted({round(last * step / 10) for step in range(11)}):
        parts.append(f'<text x="{x(tick):.1f}" y="516" text-anchor="middle">{tick}</text>')
    parts.append('<text x="605" y="540" text-anchor="middle">Experiment number</text>')
    kept = sorted((index, value) for index, value, _, tier in points if tier in {"kept", "baseline"})
    if kept:
        start, best = kept[0]
        trend = f"M{x(start):.1f} {y(best):.1f}"
        better = max if direction == "max" else min
        for index, value in kept[1:]:
            best = better(best, value)
            trend += f"H{x(index):.1f}V{y(best):.1f}"
        trend += f"H{x(last):.1f}"
        parts.append(f'<path d="{trend}V{bottom}H{x(start):.1f}Z" fill="#10b981" opacity=".09"/>')
        parts.append(f'<path d="{trend}" fill="none" stroke="#10a77d" stroke-width="3"/>')
    colors = {"baseline": "#8b80ef", "screen": "#aab9c9", "confirm": "#5597d0", "kept": "#10a77d", "uncertain": "#b45309", "near_miss": "#7e22ce"}
    for index, value, label, tier in points:
        parts.append(
            f'<circle cx="{x(index):.1f}" cy="{y(value):.1f}" r="{6 if tier == "kept" else 4}" fill="{colors[tier]}">'
            f'<title>{escape(label)} · {tier} · {value:.5g}</title></circle>'
        )
    last_label_x = -200.0
    for index, value, _, tier in sorted(points):
        if tier != "kept" or x(index) - last_label_x < 145:
            continue
        change = experiments[index - 1].hypothesis.get("change", "").strip()
        if not change:
            continue
        shown = change if len(change) <= 32 else change[:31] + "…"
        label_x = min(right - 12, x(index) + 10)
        label_y = max(top + 45, y(value) - 27)
        parts.append(f'<path d="M{x(index):.1f} {y(value)-7:.1f}L{label_x:.1f} {label_y+5:.1f}" stroke="#10a77d"/>')
        anchor = "end" if label_x > right - 225 else "start"
        parts.append(f'<text x="{label_x:.1f}" y="{label_y:.1f}" text-anchor="{anchor}" font-weight="650"><title>{escape(change)}</title>{escape(shown)}</text>')
        last_label_x = x(index)
    if kept and any(tier == "kept" for _, _, _, tier in points):
        label = f"{best:,.1f} best confirmed"
        if baseline and direction == "max":
            label += f" ({best / baseline:.2f}× baseline)"
        parts.append(f'<text x="{right-8}" y="{y(best)-13:.1f}" text-anchor="end" font-weight="700">{label}</text>')
    for index, row in enumerate(experiments, 1):
        if row.status in {"crash", "failed", "foul", "failed_quality", "failed_slo"}:
            px, py = x(index), bottom - 8
            parts.append(f'<path d="M{px-4:.1f} {py-4}l8 8m-8 0l8 -8" stroke="#d6414c" stroke-width="2"><title>{escape(row.id)} · {escape(row.status)}</title></path>')
    return heading + "".join(parts) + "</svg></section>"
