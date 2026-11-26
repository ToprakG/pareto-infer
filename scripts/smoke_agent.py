"""One-commit agent for a short engine smoke. It only changes a server flag."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml


def main() -> None:
    suite = "--suite" in sys.argv[1:]
    prompt = Path(sys.argv[-1]).read_text()
    parent = re.search(r"Parent: (\S+)", prompt)
    stage = re.search(r"Stage: (\S+)", prompt)
    attempt = re.search(r"Experiment: exp-(\d+)", prompt)
    if parent is None or stage is None or attempt is None:
        raise SystemExit("prompt is missing experiment, parent, or stage")
    path = Path("target/engine_config.yaml")
    config = yaml.safe_load(path.read_text())
    args = config.setdefault("args", {})
    proposals = [
        ("max_num_seqs", 32, 4),
        ("max_num_seqs", 32, 8),
        ("max_num_batched_tokens", 8192, 2048),
    ]
    if suite:
        proposals = [
            ("max_num_seqs", 32, 64),
            ("max_num_batched_tokens", 8192, 4096),
            ("max_num_batched_tokens", 8192, 16384),
        ]
    offset = int(attempt.group(1)) - 1
    for index in range(len(proposals)):
        flag, default, updated = proposals[(offset + index) % len(proposals)]
        current = int(args.get(flag, default))
        if current != updated:
            break
    else:
        raise SystemExit("the parent already uses all smoke settings")
    args[flag] = updated
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    hypothesis = {
        "parent_id": parent.group(1),
        "stage": stage.group(1),
        "target": "output_tok_s" if "--throughput" in sys.argv[1:] else "goodput_tok_s",
        "expected": f"serving rate changes when {flag} moves from {current} to {updated}",
        "change": f"set {flag} from {current} to {updated}",
    }
    Path("target/hypothesis.yaml").write_text(yaml.safe_dump(hypothesis, sort_keys=False))
    subprocess.run(["git", "add", "target"], check=True)
    subprocess.run(["git", "commit", "-m", hypothesis["change"]], check=True)


if __name__ == "__main__":
    main()
