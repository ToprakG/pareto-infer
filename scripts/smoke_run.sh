#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="${PARETO_PYTHON:-$repo/.venv/bin/python}"
config="${PARETO_SMOKE_ENV:-$repo/.env}"
run_dir="${PARETO_SMOKE_DIR:-$repo/.pareto/smoke-$(date -u +%Y%m%dT%H%M%SZ)}"
model="${PARETO_SMOKE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PARETO_GPU_PROVIDER=vast PARETO_GPU_DESTROY=on-exit
export VAST_GPU_NAME="${VAST_GPU_NAME:-RTX 3060}" VAST_NUM_GPUS=1
export VAST_MIN_CUDA="${VAST_MIN_CUDA:-12.8}"
export VAST_IMAGE="${VAST_IMAGE:-vllm/vllm-openai:v0.8.3}"
export VAST_MAX_DPH="${VAST_MAX_DPH:-0.12}" VAST_DISK_GB="${VAST_DISK_GB:-30}"
# This run must rent its own GPU. An existing GPU in the source .env is unrelated.
export VAST_INSTANCE_ID="" PARETO_SSH_HOST="" PARETO_API_BASE=""

if [[ "$#" == 0 || "$1" == "--check" ]]; then
  "$python" - "$config" <<'PY'
import os
import sys
from pathlib import Path

from pareto_infer.gpu import load_dotenv
from pareto_infer.vast import _public_key, max_hourly_price

load_dotenv(Path(sys.argv[1]))
print(f"GPU offer: {os.environ['VAST_GPU_NAME']} at up to ${max_hourly_price():.2f}/hr")
if not os.environ.get("VAST_API_KEY", "").strip():
    raise SystemExit("VAST_API_KEY is missing")
private = Path(os.environ.get("PARETO_SSH_KEY") or "~/.ssh/id_ed25519").expanduser()
if private.suffix == ".pub" or not private.is_file() or not _public_key():
    raise SystemExit("PARETO_SSH_KEY must point to an existing SSH private key with a matching .pub file")
print("Vast API key and SSH key files are configured. No instance rented.")
PY
  exit
fi
if [[ "$1" != "--run" ]]; then
  echo "Usage: $0 [--check | --run [run options]]" >&2
  exit 2
fi
shift
if [[ "$#" == 0 ]]; then
  printf -v agent_command '%q %q {prompt}' "$python" "$repo/scripts/smoke_agent.py"
  set -- --agent-cmd "$agent_command"
fi
if [[ -e "$run_dir" ]]; then
  echo "Smoke directory already exists: $run_dir" >&2
  exit 2
fi
mkdir -p "$(dirname "$run_dir")"
mkdir "$run_dir"
if [[ -f "$config" ]]; then
  (umask 077; cat "$config" > "$run_dir/.env")
fi
cd "$run_dir"

cleanup() {
  local result=$?
  trap - EXIT
  if [[ -f .pareto/gpu.json ]]; then
    "$python" -m pareto_infer gpu down || result=1
  fi
  if [[ -f .pareto/state.db ]]; then
    "$python" -m pareto_infer plot || result=1
  fi
  exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$python" -m pareto_infer init --model "$model" --engine vllm --workload chat-short \
  --concurrency 8 --ttft-p99 "${PARETO_SMOKE_TTFT:-2500ms}" --itl-p99 100ms
# Reload the newly rented instance from this run's .env.
unset VAST_INSTANCE_ID PARETO_SSH_HOST
"$python" -m pareto_infer run --plot --max-experiments 3 --max-hours 0.5 "$@"
