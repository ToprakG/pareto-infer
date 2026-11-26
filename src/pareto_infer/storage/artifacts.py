"""Candidate manifests live under .pareto/candidates/<id>/manifest.json."""

from __future__ import annotations

from pathlib import Path


def manifest_path(root: Path, candidate_id: str) -> Path:
    return root / ".pareto" / "candidates" / candidate_id / "manifest.json"
