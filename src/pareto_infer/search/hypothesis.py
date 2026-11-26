"""A hypothesis is data, not a paragraph the supervisor has to guess at."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


REQUIRED = ("parent_id", "stage", "target", "expected", "change")


@dataclass
class Hypothesis:
    parent_id: str
    stage: str
    target: str
    expected: str
    change: str

    def as_dict(self) -> dict[str, str]:
        return {
            "parent_id": self.parent_id,
            "stage": self.stage,
            "target": self.target,
            "expected": self.expected,
            "change": self.change,
        }


def load_hypothesis(worktree: Path) -> Hypothesis:
    path = worktree / "target" / "hypothesis.yaml"
    if not path.exists():
        raise ValueError("target/hypothesis.yaml is missing. The commit needs a structured hypothesis.")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError("hypothesis must be a mapping")
    missing = [key for key in REQUIRED if not isinstance(data.get(key), str) or not data[key].strip()]
    if missing:
        raise ValueError(f"hypothesis.yaml is missing {', '.join(missing)}")
    return Hypothesis(
        parent_id=str(data["parent_id"]),
        stage=str(data["stage"]),
        target=str(data["target"]),
        expected=str(data["expected"]),
        change=str(data["change"]),
    )


def validate_hypothesis(hypothesis: Hypothesis, *, parent_id: str, open_stage_names: set[str]) -> None:
    if hypothesis.parent_id != parent_id:
        raise ValueError(
            f"hypothesis parent {hypothesis.parent_id} does not match the selected parent {parent_id}"
        )
    if hypothesis.stage not in open_stage_names:
        opened = ", ".join(sorted(open_stage_names)) or "none"
        raise ValueError(f"stage {hypothesis.stage} is closed. Open stages: {opened}")
