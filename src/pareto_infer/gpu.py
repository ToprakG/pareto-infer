"""Where the GPUs are.

`local` and `ssh` use a machine you already have. Nebius and RunPod are looked
up by id. Vast can also rent and destroy an instance; that lives in `vast.py`
and is what `pareto-infer gpu up` and `gpu down` call.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen


_START_SERVER = """
import os
from pathlib import Path
import subprocess
import sys

env = os.environ.copy()
if sys.argv[2]:
    env["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
if sys.argv[3]:
    env["PYTHONPATH"] = sys.argv[3] + os.pathsep + env.get("PYTHONPATH", "")
if any("glm-5.3-flash-w4a16-nvfp4-k32-experts-fp8-wo" in arg.lower() for arg in sys.argv[4:]):
    env.update({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
        "SGLANG_DRAFT_LM_HEAD_FP8": "1",
        "SGLANG_PREFILL_MBO": "0",
        "SGLANG_KDA_EXTEND_BLOCK_TOKENS": "2048",
        "SGLANG_BCG_RAGGED_SHAPES": "1",
        "SGLANG_BCG_RAGGED_MAX_BS": "1",
        "SGLANG_BCG_SEPARATE_CAPTURE_SESSIONS": "1",
    })
process = subprocess.Popen(sys.argv[4:], start_new_session=True, env=env)
Path(sys.argv[1]).write_text(str(process.pid))
raise SystemExit(process.wait())
"""

_STOP_SERVER = """
import os
from pathlib import Path
import signal
import sys
import time

lease = Path(sys.argv[1])
if not lease.is_file():
    raise SystemExit(0)
pid = int(lease.read_text())
try:
    os.killpg(pid, signal.SIGTERM)
    for _ in range(30):
        time.sleep(0.1)
        os.killpg(pid, 0)
    os.killpg(pid, signal.SIGKILL)
except ProcessLookupError:
    pass
finally:
    lease.unlink(missing_ok=True)
"""


@dataclass
class GpuLink:
    provider: str
    host: str
    port: int
    user: str
    key_path: str
    api_base: str
    devices: str
    notes: list[str]

    @property
    def remote(self) -> bool:
        return self.provider != "local"

    def ssh_argv(self, remote_argv: list[str], *, tunnel_port: int | tuple[int, int] | None = None) -> list[str]:
        if not self.host:
            raise RuntimeError(self._missing())
        cmd = [
            "ssh",
            "-p",
            str(self.port),
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=4",
        ]
        if self.key_path:
            cmd.extend(["-i", str(Path(self.key_path).expanduser())])
        if tunnel_port is not None:
            forward = (f"127.0.0.1:{tunnel_port[0]}:127.0.0.1:{tunnel_port[1]}"
                       if isinstance(tunnel_port, tuple) else f"{tunnel_port}:127.0.0.1:{tunnel_port}")
            cmd.extend(["-L", forward])
        cmd.append(f"{self.user}@{self.host}")
        remote = self._remote_argv(remote_argv)
        script = "set -a; [ -f /root/.pareto-env ] && . /root/.pareto-env; set +a; exec " + shlex.join(remote)
        cmd.append("bash -lc " + shlex.quote(script))
        return cmd

    def _remote_argv(self, argv: list[str]) -> list[str]:
        if not argv:
            return []
        name = Path(argv[0]).name
        if name.startswith("python"):
            return [os.environ.get("PARETO_REMOTE_PYTHON", "python3"), *argv[1:]]
        return list(argv)

    def run(self, argv: list[str], *, timeout: int = 20, tunnel_port: int | None = None,
            input_text: str | None = None) -> subprocess.CompletedProcess[str]:
        if self.remote:
            argv = self.ssh_argv(argv, tunnel_port=tunnel_port)
        return subprocess.run(argv, input=input_text, check=False, capture_output=True, text=True, timeout=timeout)

    def popen(self, argv: list[str], *, tunnel_port: int | tuple[int, int] | None, cwd: Path, env: dict, log,
              remote_lease: str | None = None, source_path: str = ""):
        if self.remote:
            if remote_lease is not None:
                devices = env.get("CUDA_VISIBLE_DEVICES", "")
                argv = ["python3", "-c", _START_SERVER, remote_lease, devices, source_path, *self._remote_argv(argv)]
            argv = self.ssh_argv(argv, tunnel_port=tunnel_port)
            argv[1:1] = ["-tt", "-o", "ExitOnForwardFailure=yes"]
        return subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def stop_server(self, remote_lease: str) -> None:
        result = self.run(["python3", "-c", _STOP_SERVER, remote_lease], timeout=20)
        if result.returncode:
            raise RuntimeError("could not stop the remote serving process group")

    def _missing(self) -> str:
        if self.provider == "vast":
            return "No Vast instance is up. Run `pareto-infer gpu up`, or set VAST_INSTANCE_ID."
        if self.provider == "nebius":
            return "Nebius instance has no SSH host yet. Set NEBIUS_INSTANCE_ID with the nebius CLI, or set PARETO_SSH_HOST."
        if self.provider == "runpod":
            return "RunPod pod has no SSH host yet. Set RUNPOD_POD_ID, or set PARETO_SSH_HOST."
        return "PARETO_SSH_HOST is empty."


def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines. Existing environment variables win."""
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def set_env_values(path: Path, values: dict[str, str]) -> None:
    """Replace named keys in a dotenv file. Other lines, including secrets, stay as they are."""
    lines = path.read_text().splitlines() if path.exists() else []
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            out.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in values:
            out.append(f"{key}={values[key]}")
            seen.add(key)
        else:
            out.append(line)
    for key, value in values.items():
        if key not in seen:
            out.append(f"{key}={value}")
    path.write_text("\n".join(out) + "\n")
    for key, value in values.items():
        os.environ[key] = value


def redact(text: str) -> str:
    for name in ("VAST_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "RUNPOD_API_KEY"):
        value = os.environ.get(name) or ""
        if value:
            text = text.replace(value, f"${name}")
    return text


def push_secret_env(link: GpuLink) -> None:
    """Write the Hugging Face token on the instance over SSH stdin. It is not put on the command line."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if not link.remote or not link.host or not token:
        return
    if not link.host:
        raise RuntimeError(link._missing())
    body = f"HF_TOKEN={shlex.quote(token)}\nHUGGING_FACE_HUB_TOKEN={shlex.quote(token)}\n"
    cmd = [
        "ssh",
        "-p",
        str(link.port),
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]
    if link.key_path:
        cmd.extend(["-i", str(Path(link.key_path).expanduser())])
    cmd.append(f"{link.user}@{link.host}")
    cmd.append("cat > /root/.pareto-env && chmod 600 /root/.pareto-env")
    proc = subprocess.run(cmd, input=body, text=True, capture_output=True, timeout=30)
    if proc.returncode != 0:
        detail = redact((proc.stderr or proc.stdout or "ssh failed").strip())
        raise RuntimeError(f"Could not install the Hugging Face token on the instance: {detail}")


def link_from_env() -> GpuLink:
    provider = (os.environ.get("PARETO_GPU_PROVIDER") or "local").strip().lower()
    known = {"local", "ssh", "vast", "nebius", "runpod"}
    notes: list[str] = []
    if provider not in known:
        notes.append(f"Unknown PARETO_GPU_PROVIDER {provider!r}. Using local.")
        provider = "local"
    return GpuLink(
        provider=provider,
        host=(os.environ.get("PARETO_SSH_HOST") or "").strip(),
        port=int(os.environ.get("PARETO_SSH_PORT") or "22"),
        user=(os.environ.get("PARETO_SSH_USER") or "root").strip(),
        key_path=(os.environ.get("PARETO_SSH_KEY") or "").strip(),
        api_base=(os.environ.get("PARETO_API_BASE") or "").strip().rstrip("/"),
        devices=(os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip(),
        notes=notes,
    )


def resolve_link(link: GpuLink, opener=None) -> GpuLink:
    """Fill the SSH host from a provider API when the user gave an instance id and no host."""
    if link.provider == "local" or link.host:
        return link
    fetch = opener or urlopen
    if link.provider == "vast":
        host, port, note = _vast_ssh(fetch)
    elif link.provider == "nebius":
        host, port, note = _nebius_ssh()
    elif link.provider == "runpod":
        host, port, note = _runpod_ssh(fetch)
    else:
        host, port, note = "", link.port, ""
    if note:
        link.notes.append(note)
    if host:
        link.host = host
        link.port = port or link.port
    return link


def ssh_from_vast_payload(payload: dict | list, instance_id: str) -> tuple[str, int]:
    rows = payload if isinstance(payload, list) else payload.get("instances") or []
    wanted = str(instance_id)
    for row in rows:
        if str(row.get("id")) != wanted:
            continue
        host = str(row.get("ssh_host") or row.get("public_ipaddr") or "")
        port = int(row.get("ssh_port") or 22)
        if not host:
            raise RuntimeError(f"Vast instance {wanted} has no ssh_host.")
        return host, port
    raise RuntimeError(f"Vast instance {wanted} was not in the account instance list.")


def _vast_ssh(opener) -> tuple[str, int, str]:
    key = os.environ.get("VAST_API_KEY") or ""
    instance = os.environ.get("VAST_INSTANCE_ID") or ""
    if not key or not instance:
        return "", 22, "Set VAST_API_KEY and VAST_INSTANCE_ID, or set PARETO_SSH_HOST."
    import urllib.parse

    filters = urllib.parse.quote(json.dumps({"id": {"eq": int(instance)}}))
    request = Request(
        f"https://console.vast.ai/api/v1/instances/?limit=25&select_filters={filters}",
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
    )
    with opener(request, timeout=20) as response:
        payload = json.loads(response.read().decode())
    host, port = ssh_from_vast_payload(payload, instance)
    return host, port, f"Vast instance {instance} at {host}:{port}"


def _nebius_ssh() -> tuple[str, int, str]:
    instance = os.environ.get("NEBIUS_INSTANCE_ID") or ""
    if shutil.which("nebius") is None or not instance:
        return "", 22, "Set PARETO_SSH_HOST, or install the nebius CLI and set NEBIUS_INSTANCE_ID."
    cmd = ["nebius", "compute", "instance", "get", "--id", instance, "--format", "json"]
    profile = os.environ.get("NEBIUS_PROFILE") or ""
    if profile:
        cmd.extend(["-p", profile])
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        return "", 22, proc.stderr.strip() or "nebius compute instance get failed. Set PARETO_SSH_HOST."
    host = _find_ip(json.loads(proc.stdout or "{}"))
    if not host:
        return "", 22, "Nebius returned no public address. Set PARETO_SSH_HOST."
    return host, 22, f"Nebius instance {instance} at {host}"


def _runpod_ssh(opener) -> tuple[str, int, str]:
    key = os.environ.get("RUNPOD_API_KEY") or ""
    pod = os.environ.get("RUNPOD_POD_ID") or ""
    if not key or not pod:
        return "", 22, "Set RUNPOD_API_KEY and RUNPOD_POD_ID, or set PARETO_SSH_HOST."
    body = json.dumps(
        {
            "query": "query pod($id: String!) { pod(input: {podId: $id}) { id desiredStatus runtime { ports { ip isIpPublic privatePort publicPort type } } } }",
            "variables": {"id": pod},
        }
    ).encode()
    request = Request(
        "https://api.runpod.io/graphql",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with opener(request, timeout=20) as response:
        payload = json.loads(response.read().decode())
    ports = (((payload.get("data") or {}).get("pod") or {}).get("runtime") or {}).get("ports") or []
    for item in ports:
        if item.get("isIpPublic") and str(item.get("privatePort")) in {"22", "22"}:
            return str(item.get("ip")), int(item.get("publicPort") or 22), f"RunPod pod {pod}"
    return "", 22, "RunPod pod has no public SSH port yet. Set PARETO_SSH_HOST."


def _find_ip(node) -> str:
    if isinstance(node, dict):
        for key in ("address", "ip_address", "public_ip_address", "ipAddress"):
            value = node.get(key)
            if isinstance(value, str) and value.count(".") == 3:
                return value
            if isinstance(value, dict):
                found = _find_ip(value)
                if found:
                    return found
        for value in node.values():
            found = _find_ip(value)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_ip(value)
            if found:
                return found
    return ""
