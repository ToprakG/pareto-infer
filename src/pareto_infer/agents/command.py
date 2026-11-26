"""Invoke whatever coding agent the user brought. The harness does not embed one."""

from __future__ import annotations

import shlex
import os
import signal
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


PRESETS = {
    "claude": 'claude -p "$(cat {prompt})"',
    "codex": f"{shlex.quote(sys.executable)} -m pareto_infer.agents.codex {{prompt}}",
    "opencode": 'opencode run "$(cat {prompt})"',
}


@dataclass
class AgentResult:
    ok: bool
    returncode: int
    output: str


class CommandAgent:
    """Run a user-supplied command. `{prompt}` is replaced with the prompt file path."""

    def __init__(self, command: str):
        self.command = command

    def run(self, prompt_path: Path, cwd: Path, timeout: int) -> AgentResult:
        rendered = self.command.replace("{prompt}", shlex.quote(str(prompt_path)))
        binary = shlex.split(rendered)[0]
        if shutil.which(binary) is None and not Path(binary).exists():
            return AgentResult(False, 127, f"agent command not found: {binary}")
        credential_names = {"VAST_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "RUNPOD_API_KEY"}
        agent_env = {key: value for key, value in os.environ.items() if key not in credential_names}
        with subprocess.Popen(
            rendered,
            env=agent_env,
            cwd=cwd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        ) as proc:
            try:
                output, _ = proc.communicate(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.communicate()
                except ProcessLookupError:
                    proc.communicate()
                raise
        return AgentResult(proc.returncode == 0, proc.returncode, (output or "")[-4000:])
