"""GPU discovery. Ceilings are computed for the machine in front of us."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Gpu:
    index: int
    name: str
    vram_gb: float
    compute_capability: tuple[int, int]

    @property
    def sm(self) -> str:
        major, minor = self.compute_capability
        return f"sm{major}{minor}"


@dataclass
class Hardware:
    gpus: list[Gpu]
    measured_copy_gbps: float | None = None
    sheet_bandwidth_gbps: float | None = None
    decode_floor_tok_s: float | None = None
    notes: list[str] | None = None

    def to_json(self) -> dict:
        payload = asdict(self)
        payload["gpus"] = [
            {
                "index": gpu.index,
                "name": gpu.name,
                "vram_gb": gpu.vram_gb,
                "compute_capability": list(gpu.compute_capability),
            }
            for gpu in self.gpus
        ]
        return payload

    @classmethod
    def from_json(cls, data: dict) -> Hardware:
        gpus = [
            Gpu(
                index=int(item["index"]),
                name=str(item["name"]),
                vram_gb=float(item["vram_gb"]),
                compute_capability=(
                    int(item["compute_capability"][0]),
                    int(item["compute_capability"][1]),
                ),
            )
            for item in data.get("gpus") or []
        ]
        return cls(
            gpus=gpus,
            measured_copy_gbps=data.get("measured_copy_gbps"),
            sheet_bandwidth_gbps=data.get("sheet_bandwidth_gbps"),
            decode_floor_tok_s=data.get("decode_floor_tok_s"),
            notes=list(data.get("notes") or []),
        )


# Published sheet bandwidths, used only as a label next to the measured copy.
_SHEET_GBPS = {
    (9, 0): 3350.0,  # H100 SXM
    (8, 9): 1008.0,  # RTX 4090, L40S is lower; this is a label, not a measurement
    (8, 0): 2039.0,  # A100 80GB SXM
    (10, 0): 8000.0,  # B200 class, order-of-magnitude label
}


def detect_hardware(link=None) -> Hardware:
    from pareto_infer.gpu import link_from_env, resolve_link

    notes: list[str] = []
    gpu_link = link if link is not None else resolve_link(link_from_env())
    notes.extend(gpu_link.notes)
    query = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    if not gpu_link.remote and shutil.which("nvidia-smi") is None:
        return Hardware(gpus=[], notes=notes + ["nvidia-smi is not on PATH. No GPU was discovered."])
    if gpu_link.remote and not gpu_link.host:
        return Hardware(gpus=[], notes=notes + [gpu_link._missing()])
    try:
        proc = gpu_link.run(query, timeout=30)
    except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
        return Hardware(gpus=[], notes=notes + [f"nvidia-smi failed: {exc}"])
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "nvidia-smi returned non-zero"
        where = f"{gpu_link.user}@{gpu_link.host}" if gpu_link.remote else "this machine"
        return Hardware(gpus=[], notes=notes + [f"nvidia-smi on {where}: {detail}"])
    gpus: list[Gpu] = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        major, minor = (int(piece) for piece in parts[3].split("."))
        gpus.append(
            Gpu(
                index=int(parts[0]),
                name=parts[1],
                vram_gb=float(parts[2]) / 1024.0,
                compute_capability=(major, minor),
            )
        )
    sheet = None
    if gpus:
        sheet = _SHEET_GBPS.get(gpus[0].compute_capability)
        if sheet is None:
            notes.append(
                f"No sheet bandwidth on file for {gpus[0].sm}. "
                "The decode floor uses a measured copy when one exists."
            )
    if gpu_link.remote:
        notes.append(f"GPUs queried over SSH at {gpu_link.user}@{gpu_link.host}:{gpu_link.port} ({gpu_link.provider}).")
    return Hardware(gpus=gpus, sheet_bandwidth_gbps=sheet, notes=notes)


def save_hardware(hardware: Hardware, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hardware.to_json(), indent=2) + "\n")


def load_hardware(path: Path) -> Hardware:
    return Hardware.from_json(json.loads(path.read_text()))


def apply_ceilings(hardware: Hardware, streamed_gb: float | None, bandwidth_gbps: float | None) -> Hardware:
    hardware.measured_copy_gbps = bandwidth_gbps
    if streamed_gb and bandwidth_gbps and bandwidth_gbps > 0:
        hardware.decode_floor_tok_s = bandwidth_gbps / streamed_gb
    return hardware
