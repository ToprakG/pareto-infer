"""Frozen workloads. Prompt text is generated so a preset stays a small file."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

PRESETS = {
    "chat-short": {"prompts": 64, "prompt_tokens": 128, "new_tokens": 64},
    "chat-medium": {"prompts": 64, "prompt_tokens": 512, "new_tokens": 256},
    "rag-long": {"prompts": 32, "prompt_tokens": 4096, "new_tokens": 256},
    "code-gen": {"prompts": 64, "prompt_tokens": 1024, "new_tokens": 512},
}

_SEEDS = [
    "Explain the tradeoff in the following design notes.",
    "Review this incident writeup and list the next checks.",
    "Rewrite the request as a concise operational summary.",
    "Answer the question using only the notes below.",
]


@dataclass
class Workload:
    name: str
    prompts: list[str]
    holdout: list[str]
    prompt_tokens: int
    new_tokens: int


def materialize(name_or_path: str, root: Path) -> Workload:
    path = Path(name_or_path)
    if path.suffix == ".jsonl" and path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        prompts = [str(row.get("prompt") or row["text"]) for row in rows]
        prompts = list(dict.fromkeys(prompts))
        if len(prompts) < 2:
            raise ValueError("custom workload needs at least two distinct prompts for a disjoint holdout")
        holdout = prompts[-max(1, len(prompts) // 5) :]
        train = prompts[: len(prompts) - len(holdout)]
        workload = Workload(path.stem, train, holdout, prompt_tokens=0, new_tokens=int(rows[0].get("max_tokens") or 128))
    elif name_or_path in PRESETS:
        spec = PRESETS[name_or_path]
        texts = [_pad(seed, spec["prompt_tokens"], index) for index, seed in enumerate(_cycle(spec["prompts"]))]
        split = max(1, spec["prompts"] // 5)
        workload = Workload(
            name_or_path,
            texts[split:],
            [_pad(_SEEDS[index % len(_SEEDS)], spec["prompt_tokens"] * (1 + index % 3) // 2, index)
             for index in range(split)],
            prompt_tokens=spec["prompt_tokens"],
            new_tokens=spec["new_tokens"],
        )
    else:
        raise FileNotFoundError(
            f"Unknown workload {name_or_path!r}. Use one of {sorted(PRESETS)} or a .jsonl path."
        )
    out = root / ".pareto" / "workloads"
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "workload.jsonl", workload.prompts, workload.new_tokens)
    _write_jsonl(out / "holdout.jsonl", workload.holdout, workload.new_tokens)
    return workload


def _cycle(count: int) -> list[str]:
    return [_SEEDS[i % len(_SEEDS)] for i in range(count)]


def _pad(seed: str, target_tokens: int, index: int) -> str:
    # ~1.3 tokens per whitespace word is a stand-in until a tokenizer is present.
    words_needed = max(8, int(target_tokens / 1.3))
    filler = [f"note{index}-{n}" for n in range(words_needed)]
    return seed + " " + " ".join(filler)


def _write_jsonl(path: Path, prompts: list[str], new_tokens: int) -> None:
    lines = [json.dumps({"prompt": prompt, "max_tokens": new_tokens}) for prompt in prompts]
    path.write_text("\n".join(lines) + "\n")
