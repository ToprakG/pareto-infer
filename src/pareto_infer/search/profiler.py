"""Capture evidence the agent can read. Never invent kernel times."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def capture(dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Profile snapshot.",
        "This file records what the machine exposed. It is not a kernel trace unless a profiler wrote one beside it.",
        "",
    ]
    from pareto_infer.gpu import link_from_env, resolve_link

    link = resolve_link(link_from_env())
    lines.extend(link.notes)
    if link.remote and not link.host:
        lines.append(link._missing())
    elif not link.remote and shutil.which("nvidia-smi") is None:
        lines.append("nvidia-smi is not installed, so no device snapshot was taken.")
    else:
        try:
            proc = link.run(
                ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used", "--format=csv"],
                timeout=20,
            )
            lines.append(proc.stdout.strip() or proc.stderr.strip() or "nvidia-smi produced no output")
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            lines.append(f"nvidia-smi failed: {exc}")
    text = "\n".join(lines) + "\n"
    dest.write_text(text)
    return text
