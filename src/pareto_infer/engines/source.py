"""Pinned worktrees and cached native builds for editable inference engines."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SGLANG_REVISION = "0bcd822377da7b5718e674eaf9c870d349424dd1"
SGLANG_IMAGE = "lmsysorg/sglang:v0.5.19-cu129"


@dataclass(frozen=True)
class SourcePin:
    repository: str
    revision: str
    image: str
    import_root: str
    package: str
    native_prefix: str
    native_package: str


def source_pin(engine: str) -> SourcePin:
    return {
        "sglang": SourcePin("sgl-project/sglang", SGLANG_REVISION, SGLANG_IMAGE,
                            "python", "sglang", "sgl-kernel/", "sgl_kernel"),
        "vllm": SourcePin("vllm-project/vllm", "01efc7ef781391e744ed08c3292817a773d654e6",
                          "vllm/vllm-openai:v0.10.2", ".", "vllm", "csrc/", "vllm"),
        "trtllm": SourcePin("NVIDIA/TensorRT-LLM", "51f5ef32b695f421dd27727f3935052015c945f9",
                            "nvcr.io/nvidia/tensorrt-llm/release:1.2.0", ".", "tensorrt_llm",
                            "cpp/tensorrt_llm/", "tensorrt_llm"),
    }[engine]


# This worker is also copied into source deployment bundles.
_CHECKOUT = r"""
import fcntl
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import tokenize
from pathlib import Path

cache = Path(sys.argv[1])
pin, patch, recipe, runtime = json.load(sys.stdin)
revision = pin["revision"]
cache.mkdir(parents=True, exist_ok=True)
lock = (cache / "checkout.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX)
repo = cache / "repository.git"

def git(*args, cwd=repo, input=None):
    return subprocess.run(["git", *args], cwd=cwd, input=input, check=True,
                          stdout=subprocess.PIPE).stdout

if not repo.exists():
    git("init", "--bare", str(repo), cwd=cache)
if subprocess.run(["git", "cat-file", "-e", revision + "^{commit}"], cwd=repo,
                  capture_output=True).returncode:
    git("fetch", "--depth=1", "https://github.com/" + pin["repository"] + ".git", revision)

patch_key = hashlib.sha256(patch.encode()).hexdigest() if patch else "baseline"
worktree = cache / patch_key
ready = cache / (patch_key + ".ready")
def validate_patch():
    python_prefix = str(Path(pin["import_root"]) / pin["package"]) + "/"
    native_suffixes = {".cc", ".cpp", ".c", ".h", ".hpp", ".cuh", ".cu", ".hip"}
    names = git("diff", "--cached", "--name-only", "--no-renames", "-z", cwd=worktree).split(b"\0")
    changed = [os.fsdecode(name) for name in names if name]
    has_native = False
    if patch and not changed:
        raise ValueError("patch produced no source changes")
    for name in changed:
        file = worktree / name
        if file.is_symlink():
            raise ValueError("patched source cannot be a symlink")
        if name.startswith(python_prefix) and file.suffix == ".py":
            if file.is_file() and not runtime:
                with tokenize.open(file) as stream:
                    compile(stream.read(), str(file), "exec")
        elif name.startswith(pin["native_prefix"]) and file.suffix in native_suffixes:
            has_native = True
        else:
            raise ValueError(f"patch must change Python source under {python_prefix} or native kernel sources")
    if has_native and not recipe:
        raise ValueError("native changes require an operator-provided build recipe")
    return has_native

if not worktree.is_dir() or not ready.is_file():
    if worktree.exists():
        git("worktree", "remove", "--force", str(worktree))
    git("worktree", "prune")
    git("worktree", "add", "--detach", str(worktree), revision)
    try:
        if patch:
            git("apply", "--index", "-", cwd=worktree, input=patch.encode())
        has_native = validate_patch()
        ready.touch()
    except BaseException:
        git("worktree", "remove", "--force", str(worktree))
        raise
else:
    has_native = validate_patch()

if not runtime:
    print(worktree)
    raise SystemExit(0)

import_root = worktree / pin["import_root"]
package = import_root / pin["package"]
if pin["package"] != "sglang":
    spec = importlib.util.find_spec(pin["package"])
    if spec is None or not spec.origin:
        raise RuntimeError("pinned engine package is missing from the worker image")
    installed = Path(spec.origin).parent
    for path in installed.rglob("*"):
        if not path.is_file() or not (".so" in path.name or path.name == "_version.py"):
            continue
        destination = package / path.relative_to(installed)
        if not destination.exists() and not destination.is_symlink():
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(path)

paths = [str(import_root)]
if has_native:
    devices = ""
    if shutil.which("nvidia-smi"):
        devices = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    toolchain = [sys.version, platform.machine(), devices, os.environ.get("CUDAARCHS"),
                 os.environ.get("TORCH_CUDA_ARCH_LIST"), os.environ.get("CUDA_VERSION")]
    key = hashlib.sha256(json.dumps([revision, patch_key, recipe, toolchain]).encode()).hexdigest()
    builds = cache / "builds"
    builds.mkdir(exist_ok=True)
    artifacts = builds / key
    if not artifacts.is_dir():
        with tempfile.TemporaryDirectory(dir=builds) as directory:
            scratch = Path(directory)
            source = scratch / "source"
            recipe_path = scratch / "build.sh"
            recipe_path.write_text(recipe)
            output = scratch / "site"
            output.mkdir()
            env = os.environ.copy()
            for var in ("VAST_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "RUNPOD_API_KEY"):
                env.pop(var, None)
            env.setdefault("CCACHE_DIR", str(cache / "ccache"))
            compiler_cache = cache / "compiler-cache"
            compiler_cache.mkdir(exist_ok=True)
            git("worktree", "add", "--detach", str(source), revision)
            try:
                git("apply", "--index", "-", cwd=source, input=patch.encode())
                subprocess.run(["sh", str(recipe_path), str(source), str(output), str(compiler_cache)],
                               cwd=source, env=env, stdout=sys.stderr, check=True)
                if not (output / pin["native_package"]).is_dir() or not any(output.rglob("*.so")):
                    raise RuntimeError("native build did not stage an importable package with shared libraries")
                output.rename(artifacts)
            finally:
                git("worktree", "remove", "--force", "--force", str(source))
    paths.insert(0, str(artifacts))
print(os.pathsep.join(paths))
"""


def source_payload(engine: str, *, patch: str = "", recipe: str = "", runtime: bool = False) -> str:
    from dataclasses import asdict

    return json.dumps([asdict(source_pin(engine)), patch, recipe, runtime])


def stage_source(cache: Path, *, engine: str = "sglang", link=None, patch: str = "",
                 recipe: str = "", runtime: bool = False, timeout: int = 240) -> str:
    payload = source_payload(engine, patch=patch, recipe=recipe, runtime=runtime)
    python = "python3" if link is not None and link.remote else sys.executable
    command = [python, "-c", _CHECKOUT, str(cache)]
    if link is not None and link.remote:
        result = link.run(command, timeout=timeout, input_text=payload)
    else:
        result = subprocess.run(command, input=payload, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"could not stage pinned {engine} source: {result.stderr.strip()[-1600:]}")
    return result.stdout.strip().splitlines()[-1]
