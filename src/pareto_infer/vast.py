"""Rent and destroy a Vast.ai instance.

Search, create, and delete go through the Vast API. Nothing here prints the
API key or the Hugging Face token. `gpu up` creates. `run` destroys what this
process created when it exits, unless PARETO_GPU_DESTROY=never.
"""

from __future__ import annotations

import json
import os
import shlex
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pareto_infer.gpu import GpuLink, link_from_env, push_secret_env, redact, resolve_link, set_env_values


API = "https://console.vast.ai/api/v0"


@dataclass
class GpuSession:
    instance_id: str
    created: bool
    host: str
    port: int
    gpu_name: str
    dph: float

    def summary(self) -> str:
        price = f"${self.dph:.3f}/hr" if self.dph else "price unknown"
        where = f"{self.host}:{self.port}" if self.host else "ssh not ready"
        return f"vast instance {self.instance_id} {self.gpu_name} {where} {price}"


def search_query_from_env() -> dict:
    name = (os.environ.get("VAST_GPU_NAME") or "RTX 4090").strip()
    count = int(os.environ.get("VAST_NUM_GPUS") or "1")
    query = {
        "gpu_name": {"eq": name},
        "num_gpus": {"eq": count},
        "reliability": {"gte": 0.95},
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "direct_port_count": {"gte": 1},
        "type": "ondemand",
        "order": [["dph_total", "asc"]],
        "limit": 100,
    }
    machine_id = (os.environ.get("VAST_MACHINE_ID") or "").strip()
    if machine_id:
        query["machine_id"] = {"eq": int(machine_id)}
    # A far host makes every SSH-tunnelled request look slow, and the benchmark
    # talks to the server through that tunnel. Keep the box close to the client.
    minimum_inet = (os.environ.get("VAST_MIN_INET_MBPS") or "").strip()
    if minimum_inet:
        query["inet_down"] = {"gte": float(minimum_inet)}
    if os.environ.get("PARETO_VAST_PREFER_DOWNLOAD_SPEED") == "1":
        cap = max_hourly_price()
        query["dph_total"] = {"lte": cap}
        query["order"] = [["inet_down", "desc"], ["dph_total", "asc"]]
    transfer_cap = (os.environ.get("VAST_MAX_INET_DOWN_COST") or "").strip()
    if transfer_cap:
        query["inet_down_cost"] = {"lte": float(transfer_cap)}
    storage = (os.environ.get("VAST_DISK_GB") or "").strip()
    if storage:
        query["allocated_storage"] = float(storage)
        query["disk_space"] = {"gte": float(storage)}
    minimum_cuda = (os.environ.get("VAST_MIN_CUDA") or "").strip()
    if minimum_cuda:
        query["cuda_max_good"] = {"gte": float(minimum_cuda)}
    return query


def geo_filter() -> list[str]:
    raw = (os.environ.get("VAST_GEOLOCATION") or "").strip()
    return [piece.strip().lower() for piece in raw.split(",") if piece.strip()]


def in_region(offer: dict, regions: list[str]) -> bool:
    if not regions:
        return True
    place = str(offer.get("geolocation") or "").lower()
    return any(region in place for region in regions)


def max_hourly_price() -> float:
    raw = (os.environ.get("VAST_MAX_DPH") or "").strip()
    if not raw:
        raise RuntimeError("Set VAST_MAX_DPH in .env before renting. That is the most you will pay per hour.")
    return float(raw)


def ranked_offers(offers: list[dict], cap: float) -> list[dict]:
    regions = geo_filter()
    ranked: list[tuple[float, dict]] = []
    for offer in offers:
        if not in_region(offer, regions):
            continue
        price = float(offer.get("dph_total") or offer.get("dph_base") or 1e9)
        if price <= cap:
            ranked.append((price, offer))
    if not ranked:
        cheapest = min((float(offer.get("dph_total") or 1e9) for offer in offers if in_region(offer, regions)), default=None)
        seen = f" The cheapest listed offer was ${cheapest:.3f}/hr." if cheapest is not None else ""
        where = f" in {', '.join(regions)}" if regions else ""
        raise RuntimeError(f"No rentable offer{where} at or under ${cap:.2f}/hr.{seen}")
    if os.environ.get("PARETO_VAST_PREFER_DOWNLOAD_SPEED") == "1":
        ranked.sort(key=lambda item: (-float(item[1].get("inet_down") or 0), item[0]))
    else:
        ranked.sort(key=lambda item: item[0])
    return [offer for _, offer in ranked]


def pick_offer(offers: list[dict], cap: float) -> dict:
    return ranked_offers(offers, cap)[0]


def create_body() -> dict:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    env: dict[str, str] = {}
    if token:
        env["HF_TOKEN"] = token
        env["HUGGING_FACE_HUB_TOKEN"] = token
    public = _public_key()
    onstart = ""
    if public:
        onstart = (
            "#!/bin/sh\nset -eu\numask 077\n"
            "install -d -o root -g root -m 700 /root/.ssh\n"
            "touch /root/.ssh/authorized_keys\n"
            "chown root:root /root/.ssh/authorized_keys\n"
            "chmod 600 /root/.ssh/authorized_keys\n"
            f"printf '%s\\n' {shlex.quote(public)} >> /root/.ssh/authorized_keys\n"
        )
    return {
        "image": (os.environ.get("VAST_IMAGE") or "vllm/vllm-openai:latest").strip(),
        "disk": float(os.environ.get("VAST_DISK_GB") or "100"),
        "label": "pareto-infer",
        "runtype": "ssh_direct",
        "cancel_unavail": True,
        "env": env,
        "onstart": onstart,
    }


def ensure_vast(root: Path, opener=None, probe=None, sleeper=time.sleep) -> GpuSession:
    """Attach to VAST_INSTANCE_ID, or rent the cheapest offer under VAST_MAX_DPH."""
    opener = opener or urlopen
    env_path = root / ".env"
    existing = (os.environ.get("VAST_INSTANCE_ID") or "").strip()
    link = link_from_env()
    if existing or link.host:
        resolved = resolve_link(link, opener=opener) if not link.host else link
        session = _session_from_disk(root, existing, resolved, created=False)
        _remember(root, env_path, session)
        if probe:
            probe(resolved)
        return session

    _register_ssh_key(opener)
    offers = _request(opener, "POST", f"{API}/bundles/", search_query_from_env()).get("offers") or []
    errors: list[str] = []
    for offer in ranked_offers(offers, max_hourly_price())[:2]:
        try:
            return _rent(root, env_path, offer, opener, probe, sleeper)
        except Exception as exc:
            errors.append(redact(str(exc)))
    raise RuntimeError("Could not keep a Vast instance. " + " | ".join(errors))


def _rent(root, env_path, offer, opener, probe, sleeper) -> GpuSession:
    created = _request(opener, "PUT", f"{API}/asks/{offer['id']}/", create_body())
    instance_id = str(created.get("new_contract") or "")
    if not instance_id:
        raise RuntimeError("Vast accepted the offer but returned no instance id.")
    try:
        _attach_instance_key(opener, instance_id)
        host, port, actual_price = wait_for_ssh(
            instance_id, opener=opener, sleeper=sleeper, max_price=max_hourly_price()
        )
    except (Exception, KeyboardInterrupt):
        _request(opener, "DELETE", f"{API}/instances/{instance_id}/")
        raise
    session = GpuSession(
        instance_id=instance_id,
        created=True,
        host=host,
        port=port,
        gpu_name=str(offer.get("gpu_name") or os.environ.get("VAST_GPU_NAME") or ""),
        dph=actual_price if actual_price is not None else float(offer.get("dph_total") or 0),
    )
    _remember(root, env_path, session)
    ready = link_from_env()
    try:
        if probe:
            probe(ready)
        else:
            _wait_for_login(ready, sleeper, instance_id=instance_id, opener=opener)
            push_secret_env(ready)
            _wait_for_device(ready, sleeper)
    except (Exception, KeyboardInterrupt):
        release_vast(root, opener=opener, force=True)
        raise
    return session


def release_vast(root: Path, opener=None, force: bool = False) -> str:
    """Destroy the instance when this run created it, or when force is set.

    Returns a short status line. An empty instance id is a no-op.
    """
    opener = opener or urlopen
    path = root / ".pareto" / "gpu.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    instance_id = str(record.get("instance_id") or os.environ.get("VAST_INSTANCE_ID") or "").strip()
    created = bool(record.get("created"))
    policy = (os.environ.get("PARETO_GPU_DESTROY") or "on-exit").strip().lower()
    if not instance_id:
        return "no vast instance to destroy"
    if not force and policy == "never":
        return f"left vast instance {instance_id} running"
    if not force and policy != "always" and not created:
        return f"left existing vast instance {instance_id} running"
    _request(opener, "DELETE", f"{API}/instances/{instance_id}/")
    set_env_values(root / ".env", {"VAST_INSTANCE_ID": "", "PARETO_SSH_HOST": "", "PARETO_SSH_PORT": "22"})
    if path.exists():
        path.unlink()
    return f"destroyed vast instance {instance_id}"


def _instances_url(instance_id: str) -> str:
    """Vast retired GET /api/v0/instances/ (it now returns 410)."""
    import urllib.parse

    filters = urllib.parse.quote(json.dumps({"id": {"eq": int(instance_id)}}))
    return f"https://console.vast.ai/api/v1/instances/?limit=25&select_filters={filters}"


def wait_for_ssh(
    instance_id: str, opener, sleeper=time.sleep, attempts: int = 180, *, max_price: float | None = None
) -> tuple[str, int, float | None]:
    last = "no status"
    for _ in range(attempts):
        payload = _request(opener, "GET", _instances_url(instance_id))
        row = _find_instance(payload, instance_id)
        if row is None:
            last = "not in the instance list yet"
        else:
            confirmed_price = row.get("dph_total")
            actual_price = float(confirmed_price) if confirmed_price is not None else None
            if max_price is not None and actual_price is not None and actual_price > max_price:
                raise RuntimeError(
                    f"Vast instance {instance_id} quoted ${actual_price:.4f}/hr after creation "
                    f"above the ${max_price:.2f}/hr cap"
                )
            status = str(row.get("actual_status") or "")
            if status != last:
                message = str(row.get("status_msg") or "").replace("\n", " ")[:120]
                print(f"instance {instance_id} status={status or 'pending'} {message}".rstrip(), flush=True)
            last = status or "no status"
            if status in {"exited", "unknown", "offline"}:
                raise RuntimeError(f"Vast instance {instance_id} entered {status} and will not become ready.")
            host = str(row.get("ssh_host") or row.get("public_ipaddr") or "")
            port = int(row.get("ssh_port") or 0)
            if host and port and status == "running":
                return host, port, actual_price
        sleeper(10)
    raise TimeoutError(f"Vast instance {instance_id} did not open SSH ({last}).")


def prepare_remote(link: GpuLink, model_id: str, engine: str = "vllm", *, require_avx: bool = False) -> tuple[str, str]:
    """Check the selected engine on the GPU host and cache the model weights."""
    from pareto_infer.engines.registry import REGISTRY
    from pareto_infer.templates import GLM_FLASH_MODEL

    push_secret_env(link)
    python = _remote_python(link)
    module = REGISTRY[engine].module
    large_glm = "glm-5.3-flash" in model_id.lower()
    download_workers = 48 if large_glm else 16 if "gemma-4-31b" in model_id.lower() else 2
    device_mask = f"import os; os.environ['CUDA_VISIBLE_DEVICES'] = {link.devices!r}; " if link.devices else ""
    glm_check = (
        "assert torch.cuda.device_count() == 2 and all(torch.cuda.get_device_capability(i) == (12, 0) for i in range(2)), "
        "'GLM requires both SM120 GPUs visible before downloading the model'; "
    ) if model_id == GLM_FLASH_MODEL else ""
    probe = (
        device_mask
        + ("from pathlib import Path; "
           "assert ' avx ' in Path('/proc/cpuinfo').read_text(), 'the pinned SGLang image requires AVX'; "
           if require_avx else "")
        + "import importlib; "
        f"module = importlib.import_module({module!r}); "
        "import torch; torch.cuda.init(); "
        + glm_check
        + "print(getattr(module, '__version__', 'version unavailable'))"
    )
    proc = link.run([python, "-c", probe], timeout=180)
    if proc.returncode != 0:
        detail = redact((proc.stderr or proc.stdout or "import failed").strip())[-400:]
        raise RuntimeError(f"{engine} could not initialize CUDA on the instance. Check the host driver and VAST_IMAGE. {detail}")
    cache = (os.environ.get("PARETO_REMOTE_HF_HOME") or "").strip()
    code = (
        "import os, time\n"
        + (f"os.environ['HF_HOME'] = {cache!r}\n" if cache else "")
        + "os.environ['HF_HUB_DISABLE_XET'] = '1'\n"
        "os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '45'\n"
        "os.environ['HF_XET_HIGH_PERFORMANCE'] = '1'\n"
        "os.environ['HF_XET_CHUNK_CACHE_SIZE_BYTES'] = '0'\n"
        "from huggingface_hub import HfApi, file_download, snapshot_download\n"
        "if not hasattr(file_download.constants, 'HF_HUB_DISABLE_XET'):\n"
        "    file_download.is_xet_available = lambda: False\n"
        "from requests.exceptions import ConnectionError, Timeout\n"
        "for attempt in range(4):\n"
        "    try:\n"
        f"        files = HfApi().list_repo_files({model_id!r})\n"
        "        root = [name for name in files if '/' not in name]\n"
        "        weights = [name for name in root if name.endswith('.safetensors')]\n"
        "        if any(name.startswith('model-') for name in weights):\n"
        "            weights = [name for name in weights if name != 'consolidated.safetensors']\n"
        "        if not weights:\n"
        "            weights = [name for name in root if name.startswith('pytorch_model') and name.endswith('.bin')]\n"
        "        formats = ('.json', '.model', '.txt', '.tiktoken', '.jinja', '.py')\n"
        "        files = weights + [name for name in root if name.endswith(formats) or name.startswith('tokenizer.model')]\n"
        f"        print(snapshot_download({model_id!r}, allow_patterns=files, max_workers={download_workers}))\n"
        "        break\n"
        "    except (ConnectionError, Timeout):\n"
        "        if attempt == 3:\n"
        "            raise\n"
        "        time.sleep(2 ** attempt)\n"
    )
    deadline = time.monotonic() + 3600
    for attempt in range(4):
        downloaded = link.run([python, "-c", code], timeout=max(1, int(deadline - time.monotonic())))
        if downloaded.returncode != 255 or attempt == 3 or time.monotonic() + 10 >= deadline:
            break
        print("SSH disconnected during model download. Reconnecting to the same cache.", flush=True)
        time.sleep(2 ** (attempt + 1))
    if downloaded.returncode != 0:
        detail = redact((downloaded.stderr or downloaded.stdout or "download failed").strip())[-400:]
        raise RuntimeError(f"Could not cache {model_id} on the instance. {detail}")

    version = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "version unavailable"
    snapshot = downloaded.stdout.strip().splitlines()[-1] if downloaded.stdout.strip() else ""
    if not snapshot.startswith("/"):
        raise RuntimeError("Hugging Face did not return a remote snapshot path")
    return version, snapshot


def _remote_python(link: GpuLink) -> str:
    for candidate in ("python3", "python"):
        proc = link.run([candidate, "-c", "import sys; print(sys.executable)"], timeout=60)
        if proc.returncode == 0:
            os.environ["PARETO_REMOTE_PYTHON"] = candidate
            return candidate
    raise RuntimeError("The instance has no python3 on PATH.")


def _public_key() -> str:
    raw = (os.environ.get("PARETO_SSH_KEY") or "~/.ssh/id_ed25519").strip()
    private = Path(raw).expanduser()
    public = private if private.suffix == ".pub" else Path(f"{private}.pub")
    if not public.exists():
        return ""
    return next(iter(public.read_text().strip().splitlines()), "")


def _attach_instance_key(opener, instance_id: str) -> None:
    """Team API keys cannot create account SSH keys. Attach this machine's key to the instance."""
    key = _public_key()
    if not key:
        return
    try:
        _request(opener, "POST", f"{API}/instances/{instance_id}/ssh/", {"ssh_key": key})
    except RuntimeError as exc:
        text = str(exc).lower()
        if any(piece in text for piece in ("exist", "already", "duplicate")):
            return
        raise


def _register_ssh_key(opener) -> None:
    key = _public_key()
    if not key:
        private = Path((os.environ.get("PARETO_SSH_KEY") or "~/.ssh/id_ed25519").strip()).expanduser()
        raise RuntimeError(
            f"No public key next to {private}. Vast uses it for SSH. "
            "Generate one with ssh-keygen, or point PARETO_SSH_KEY at the private key."
        )
    try:
        _request(opener, "POST", f"{API}/ssh/", {"ssh_key": key})
    except RuntimeError as exc:
        text = str(exc).lower()
        if any(piece in text for piece in ("404", "exist", "already", "duplicate", "team_ssh_keys_not_supported")):
            return
        raise


def _request(opener, method: str, url: str, payload: dict | None = None) -> dict:
    key = os.environ.get("VAST_API_KEY") or ""
    if not key:
        raise RuntimeError("VAST_API_KEY is empty.")
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    try:
        with opener(request, timeout=60) as response:
            raw = response.read().decode()
    except HTTPError as exc:
        body = exc.read().decode(errors="replace") if exc.fp is not None else ""
        raise RuntimeError(redact(f"Vast API {exc.code}: {body[:300]}")) from exc
    except URLError as exc:
        raise RuntimeError(redact(f"Vast API unreachable: {exc.reason}")) from exc
    if not raw.strip():
        return {}
    parsed = json.loads(raw)
    if isinstance(parsed, dict) and parsed.get("success") is False:
        raise RuntimeError(redact(str(parsed.get("msg") or parsed.get("error") or parsed)[:300]))
    return parsed if isinstance(parsed, dict) else {"instances": parsed}


def _find_instance(payload: dict | list, instance_id: str) -> dict | None:
    rows = payload if isinstance(payload, list) else payload.get("instances") or []
    for row in rows:
        if str(row.get("id")) == str(instance_id):
            return row
    return None


def _session_from_disk(root: Path, instance_id: str, link: GpuLink, created: bool) -> GpuSession:
    path = root / ".pareto" / "gpu.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    return GpuSession(
        instance_id=instance_id or str(record.get("instance_id") or ""),
        created=bool(record.get("created")) or created,
        host=link.host,
        port=link.port,
        gpu_name=str(record.get("gpu_name") or ""),
        dph=float(record.get("dph") or 0),
    )


def _remember(root: Path, env_path: Path, session: GpuSession) -> None:
    set_env_values(
        env_path,
        {
            "PARETO_GPU_PROVIDER": "vast",
            "VAST_INSTANCE_ID": session.instance_id,
            "PARETO_SSH_HOST": session.host,
            "PARETO_SSH_PORT": str(session.port),
        },
    )
    path = root / ".pareto" / "gpu.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "provider": "vast",
                "instance_id": session.instance_id,
                "created": session.created,
                "host": session.host,
                "port": session.port,
                "gpu_name": session.gpu_name,
                "dph": session.dph,
            },
            indent=2,
        )
        + "\n"
    )


def _wait_for_login(link: GpuLink, sleeper, attempts: int = 90, instance_id: str = "", opener=None) -> None:
    last = "no attempt"
    for attempt in range(1, attempts + 1):
        if opener is not None and instance_id and attempt % 3 == 0:
            dead = _dead_status(opener, instance_id)
            if dead:
                raise RuntimeError(dead)
            # Vast sometimes accepts the key before the container is ready and
            # then drops it. Re-assert it while we wait.
            try:
                _attach_instance_key(opener, instance_id)
            except Exception:
                pass
        try:
            proc = link.run(["true"], timeout=25)
        except (OSError, TimeoutError) as exc:
            last = str(exc)
            print(f"waiting for ssh {link.host}:{link.port} ({attempt}/{attempts})", flush=True)
            sleeper(10)
            continue
        if proc.returncode == 0:
            return
        last = redact((proc.stderr or proc.stdout or "ssh failed").strip())[-200:]
        print(f"waiting for ssh {link.host}:{link.port} ({attempt}/{attempts})", flush=True)
        sleeper(10)
    raise RuntimeError(f"SSH never accepted a login: {last}")


def _dead_status(opener, instance_id: str) -> str:
    try:
        payload = _request(opener, "GET", _instances_url(instance_id))
    except RuntimeError:
        return ""
    row = _find_instance(payload, instance_id)
    if row is None:
        return ""
    status = str(row.get("actual_status") or "")
    if status not in {"exited", "offline", "unknown"}:
        return ""
    message = str(row.get("status_msg") or "").replace("\n", " ")[:180]
    return f"Vast instance {instance_id} entered {status}. {message}".strip()


def _wait_for_device(link: GpuLink, sleeper) -> None:
    last = "no output"
    for _ in range(20):
        try:
            proc = link.run(["nvidia-smi", "-L"], timeout=30)
        except (OSError, TimeoutError) as exc:
            last = str(exc)
            sleeper(5)
            continue
        if proc.returncode == 0 and proc.stdout.strip():
            return
        last = redact((proc.stderr or proc.stdout or "nvidia-smi failed").strip())[-200:]
        sleeper(5)
    raise RuntimeError(f"SSH is up but nvidia-smi did not answer: {last}")
