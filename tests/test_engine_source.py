import difflib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pareto_infer.engines import source
from pareto_infer.export.bundle import _write_source_build
from pareto_infer.supervisor import Supervisor


def test_pinned_source_reuses_checkout_and_isolates_patches(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    file = repo / "python/sglang/launch_server.py"
    file.parent.mkdir(parents=True)
    file.write_text("value = 1\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c",
                    "user.email=test@example.com", "commit", "-qm", "seed"], check=True)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(source, "SGLANG_REVISION", revision)
    cache = tmp_path / "cache"
    cache.mkdir()
    subprocess.run(["git", "clone", "--bare", "-q", str(repo), str(cache / "repository.git")], check=True)

    path = str(file.relative_to(repo))
    patch = "".join(difflib.unified_diff(["value = 1\n"], ["value = 2\n"], "a/" + path, "b/" + path))
    baseline = Path(source.stage_source(cache))
    variant = Path(source.stage_source(cache, patch=patch))
    assert source.stage_source(cache, patch=patch) == str(variant)
    assert (baseline / path).read_text() == "value = 1\n"
    assert (variant / path).read_text() == "value = 2\n"

    invalid = "--- /dev/null\n+++ b/pyproject.toml\n@@ -0,0 +1 @@\n+changed = true\n"
    with pytest.raises(RuntimeError, match="patch must change Python source"):
        source.stage_source(cache, patch=invalid)
    assert not any(cache.glob("*/pyproject.toml"))

    broken = patch.replace("+value = 2", "+value =")
    with pytest.raises(RuntimeError, match="SyntaxError"):
        source.stage_source(cache, patch=broken)

    supervisor = Supervisor.__new__(Supervisor)
    supervisor.root = tmp_path
    supervisor.source_checkout = str(baseline)
    supervisor.db = Mock()
    supervisor.idea_check = None
    target = tmp_path / "target"
    target.mkdir()
    (target / "engine_config.yaml").write_text("engine: sglang\n")
    (target / "engine.patch").write_text(patch)
    assert supervisor._screen_idea("exp-0001", tmp_path)
    reports = tmp_path / ".pareto/experiments"
    (reports / "exp-0001/screen.json").write_text('{"status": "measured"}')
    assert not supervisor._screen_idea("exp-0002", tmp_path)
    duplicate = json.loads((reports / "exp-0002/idea.json").read_text())
    assert duplicate["status"] == "discarded"
    assert "exp-0001" in duplicate["reason"]

    script = tmp_path / "check.py"
    script.write_text(
        "from pathlib import Path\nimport sys\n"
        "assert (Path(sys.argv[1]) / 'python/sglang/launch_server.py').read_text() == 'value = 3\\n'\n"
        "print('trace replay rejected change')\nsys.exit(1)\n"
    )
    supervisor.idea_check = f"{sys.executable} {script}"
    (target / "engine.patch").write_text(patch.replace("+value = 2", "+value = 3"))
    assert not supervisor._screen_idea("exp-0003", tmp_path)
    rejected = json.loads((reports / "exp-0003/idea.json").read_text())
    assert rejected["status"] == "discarded"
    assert rejected["reason"] == "trace replay rejected change"

    native = ("--- /dev/null\n+++ b/sgl-kernel/csrc/proof.c\n@@ -0,0 +1 @@\n"
              "+int pareto_proof(void) { return 42; }\n")
    with pytest.raises(RuntimeError, match="require an operator-provided build recipe"):
        source.stage_source(cache, patch=native)
    if shutil.which("cc"):
        recipe = (
            'set -eu\nmkdir -p "$2/sgl_kernel"\n'
            'cc -shared -fPIC "$1/sgl-kernel/csrc/proof.c" -o "$2/sgl_kernel/proof.so"\n'
        )
        runtime = source.stage_source(cache, patch=native, recipe=recipe, runtime=True)
        built = Path(runtime.split(os.pathsep)[0]) / "sgl_kernel/proof.so"
        stamp = built.stat().st_mtime_ns
        assert source.stage_source(cache, patch=native, recipe=recipe, runtime=True) == runtime
        assert built.stat().st_mtime_ns == stamp
        from ctypes import CDLL

        assert CDLL(str(built)).pareto_proof() == 42

    metadata = tmp_path / ".pareto"
    (metadata / "engine-source.txt").write_text(revision + "\n")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    git = Mock()
    git._run.side_effect = ["target/engine.patch\n", patch]
    candidate = SimpleNamespace(engine="sglang", commit_sha="candidate")
    assert _write_source_build(tmp_path, bundle, candidate, git)
    pin, exported, _, is_runtime = json.loads((bundle / "source-build.json").read_text())
    assert pin["revision"] == revision
    assert exported == patch and is_runtime
    assert f"FROM {source.SGLANG_IMAGE}" in (bundle / "Dockerfile").read_text()


@pytest.mark.parametrize("engine", ["vllm", "trtllm"])
def test_editable_engine_uses_patched_python_and_release_extensions(tmp_path, monkeypatch, engine):
    from dataclasses import replace

    original_pin = source.source_pin
    pin = original_pin(engine)
    cache = tmp_path / "cache"
    repo = tmp_path / "upstream"
    module = repo / pin.package / "__init__.py"
    module.parent.mkdir(parents=True)
    module.write_text("value = 1\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c",
                    "user.email=test@example.com", "commit", "-qm", "seed"], check=True)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(source, "source_pin", lambda name: replace(original_pin(name), revision=revision))
    cache.mkdir()
    subprocess.run(["git", "clone", "--bare", "-q", str(repo), str(cache / "repository.git")], check=True)
    installed = tmp_path / "release" / pin.package
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("value = 0\n")
    (installed / "_C.so").write_bytes(b"test fixture")
    monkeypatch.setenv("PYTHONPATH", str(installed.parent))
    name = f"{pin.package}/__init__.py"
    patch = f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"
    runtime = Path(source.stage_source(cache, engine=engine, patch=patch, runtime=True))
    assert (runtime / pin.package / "_C.so").resolve() == installed / "_C.so"
    assert (runtime / name).read_text() == "value = 2\n"
