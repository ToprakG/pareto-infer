"""Summarize Kineto device kernel durations on the host that owns the trace."""

import gzip
import json
import sys
from collections import Counter
from pathlib import Path


def summarize(directory, *, include_steps=False):
    steps = Counter()
    totals = Counter()
    for path in Path(directory).rglob("*"):
        if not path.name.endswith((".json.gz", ".json")):
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            trace = json.load(stream)
        for event in trace.get("traceEvents", []):
            if event.get("ph") == "X" and event.get("name", "").startswith("step["):
                steps[event["name"]] += 1
            if event.get("cat") == "kernel" and event.get("ph") == "X":
                totals[event["name"]] += event["dur"]
    if not totals:
        raise ValueError("trace contained no device kernel timing events")
    kernels = [{"kernel": name, "summed_ms": round(us / 1000, 2),
             "percent_of_kernel_time": round(100 * us / totals.total(), 2)}
            for name, us in totals.most_common(12)]

    return {"kernels": kernels, "scheduler_steps": steps.most_common(32)} if include_steps else kernels


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1], include_steps=True), indent=2))
