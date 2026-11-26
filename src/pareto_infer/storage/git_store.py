"""Candidate code lives at refs/pareto/<id>. Resetting a worktree does not delete those refs."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


class GitError(RuntimeError):
    pass


class GitStore:
    def __init__(self, root: Path):
        self.root = root

    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.setdefault("GIT_AUTHOR_NAME", "pareto-infer")
        env.setdefault("GIT_AUTHOR_EMAIL", "pareto-infer@local")
        env.setdefault("GIT_COMMITTER_NAME", env["GIT_AUTHOR_NAME"])
        env.setdefault("GIT_COMMITTER_EMAIL", env["GIT_AUTHOR_EMAIL"])
        return env

    def ensure_repo(self) -> None:
        if not (self.root / ".git").exists():
            self._run(["init"])
        exclude = self.root / ".git" / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        text = exclude.read_text() if exclude.exists() else ""
        for line in (".pareto/", "PROMPT.md", "results.tsv"):
            if line not in text:
                text += line + "\n"
        exclude.write_text(text)

    def commit(self, paths: list[str], message: str) -> str:
        self._run(["add", "--", *paths])
        self._run(["commit", "-m", message])
        return self.rev_parse("HEAD")

    def rev_parse(self, ref: str) -> str:
        return self._run(["rev-parse", ref]).strip()

    def head(self) -> str:
        return self.rev_parse("HEAD")

    def dirty(self) -> bool:
        return bool(self._run(["status", "--porcelain"]).strip())

    def update_ref(self, name: str, sha: str) -> None:
        self._run(["update-ref", name, sha])

    def create_ref(self, name: str, sha: str) -> None:
        self._run(["update-ref", name, sha, ""])

    def worktree_add(self, path: Path, sha: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            self._run(["worktree", "remove", "--force", str(path)])
        self._run(["worktree", "add", "--detach", str(path), sha])

    def worktree_remove(self, path: Path) -> None:
        if path.exists():
            self._run(["worktree", "remove", "--force", str(path)])

    def changed_paths(self, parent: str, sha: str) -> list[str]:
        return self._run(["diff", "--no-renames", "--name-only", "-z", parent, sha]).rstrip("\0").split("\0")

    def files_outside(self, parent: str, sha: str, prefix: str = "target/") -> list[str]:
        diff = self._run(["diff", "--name-only", parent, sha])
        return [line for line in diff.splitlines() if line and not line.startswith(prefix)]

    def checkout(self, sha: str) -> None:
        self._run(["checkout", "--detach", sha])

    def _run(self, args: list[str]) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=self.root,
            check=False,
            capture_output=True,
            text=True,
            env=self._env(),
        )
        if proc.returncode != 0:
            raise GitError(proc.stderr.strip() or proc.stdout.strip() or f"git {' '.join(args)} failed")
        return proc.stdout
