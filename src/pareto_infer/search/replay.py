"""Collect parent fixtures and time a source edit before loading model weights again."""

import json
import sys
import tempfile
import time
from pathlib import Path

from pareto_infer.engines.source import source_pin, stage_source
from pareto_infer.gpu import link_from_env, resolve_link


def replay(runner, goal, parent_work, candidate_work, parent_dir):
    link = runner.link or resolve_link(link_from_env())
    fixture = parent_dir / "decode-cases.json"
    modules = Path(__file__).parent
    remote_tmp = link.run(["mktemp", "-d"], timeout=15)
    remote_tmp.check_returncode()
    directory = remote_tmp.stdout.strip()
    if not directory.startswith("/") or "\n" in directory or directory == "/":
        raise ValueError("invalid replay scratch directory")

    def upload(name, text):
        script = "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(sys.stdin.read())"
        link.run(["python3", "-c", script, directory + "/" + name], input_text=text).check_returncode()

    try:
        if not fixture.is_file():
            upload("sitecustomize.py", (modules / "decode_capture.py").read_text())
            measured = runner._evaluate(parent_work, goal, trials=0, prompt_limit=0, capture_dir=directory)
            if measured.status != "measured":
                raise RuntimeError(f"capture server failed: {measured.error}")
            gather = ("import json,pathlib,sys; print(json.dumps([json.loads(p.read_text()) for p in "
                      "sorted(pathlib.Path(sys.argv[1]).glob('case-*.json'))]))")
            captured = link.run(["python3", "-c", gather, directory], timeout=60)
            captured.check_returncode()
            cases = json.loads(captured.stdout)
            if not cases:
                raise ValueError("the diagnostic batch did not execute a supported Triton decode call")
            fixture.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=fixture.parent, delete=False) as staged:
                json.dump(cases, staged)
            Path(staged.name).replace(fixture)
        upload("compare.py", (modules / "decode_replay.py").read_text())
        cache = (Path("/var/tmp/pareto-engine") / source_pin("sglang").revision if link.remote
                 else Path(runner.source_checkout).parent)
        recipe = runner.root / ".pareto/native-build.sh"
        paths = []
        for work in (parent_work, candidate_work):
            patch = work / "target/engine.patch"
            paths.append(stage_source(cache, engine="sglang", link=link, runtime=True,
                                      patch=patch.read_text() if patch.exists() else "",
                                      recipe=recipe.read_text() if recipe.exists() else ""))
        devices = link.devices or ",".join(map(str, goal.gpus))
        timeout = max(1, min(180, int(runner.deadline - time.monotonic()))) if runner.deadline else 180
        python = "python3" if link.remote else sys.executable
        command = ["env", "CUDA_VISIBLE_DEVICES=" + devices, python, directory + "/compare.py", "--compare", *paths]
        result = link.run(command, input_text=fixture.read_text(), timeout=timeout)
        if result.returncode:
            raise RuntimeError(result.stderr[-1200:])
        return {"status": "measured", "cases": json.loads(result.stdout)}
    finally:
        # Only remove files in the private directory created by this invocation.
        link.run(["python3", "-c", "import shutil,sys; shutil.rmtree(sys.argv[1])", directory], timeout=30)
