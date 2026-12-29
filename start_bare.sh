#!/usr/bin/env bash
# Zero-build startup script for 16-card Zhenwu 810E (no buildkitd / no Docker required).
# Runs directly against the pre-installed base image:
#   docker.io/library/asllm:2.2.1-pytorch2.13.0-ubuntu24.04-sail2.2.0-cuda13.0-sglang0.5.22-vllm0.27.0-py312
#
# Usage (run on host OR inside the already-running vf-runtime container):
#   bash /bmcp/app/start_bare.sh
#
# Useful env overrides:
#   VF_POOL_PROFILE=arena|prod     (default: from pool_config.yaml)
#   VF_START_WORKERS=1|0           (default: 1; set 0 to start Redis+gateway only)
#   VF_SKIP_PIP=1|0                (default: 0; skips incremental pip install check)
#   VF_RUNTIME_NAME=vf-runtime     (persistent container name on host)
#   VF_BASE_IMAGE=docker.io/library/asllm:...
#   VF_GPU_FLAG="--privileged"     (verified on Zhenwu 810E /dev/alixpu_ppu0..15)
#   VF_PORT=8000
#   VF_API_TOKEN / VF_API_TOKENS   (auth; REQUIRED unless binding to loopback — see README)
#   VF_ALLOW_INSECURE=1            (acknowledge starting without auth on a non-loopback address)
#   VF_WAN22_LORA_PATH / VF_H3_EXEC_MODE / VF_BIREFNET_DIR   (model-path settings, forwarded to workers)
set -euo pipefail

APP_DIR="${VF_APP_DIR:-/bmcp/app}"
WORKSPACE_DIR="${VF_WORKSPACE_DIR:-/bmcp/workspace}"
MODELS_DIR="${VF_MODELS_DIR:-/bmcp/models}"
BASE_IMAGE="${VF_BASE_IMAGE:-docker.io/library/asllm:2.2.1-pytorch2.13.0-ubuntu24.04-sail2.2.0-cuda13.0-sglang0.5.22-vllm0.27.0-py312}"
RUNTIME_NAME="${VF_RUNTIME_NAME:-vf-runtime}"
CONTAINER_CLI="${CONTAINER_CLI:-nerdctl}"
PORT="${VF_PORT:-8000}"
PROFILE="${VF_POOL_PROFILE:-}"
START_WORKERS="${VF_START_WORKERS:-1}"
SKIP_PIP="${VF_SKIP_PIP:-0}"
GPU_FLAG="${VF_GPU_FLAG:---privileged}"
INSIDE_MODE="${VF_INSIDE_CONTAINER:-0}"

RUN_DIR="${WORKSPACE_DIR}/run"
LOG_DIR="${WORKSPACE_DIR}/logs"

# Auto-detect whether we are executing inside the runtime container or on the host.
in_container() {
  [[ "${INSIDE_MODE}" == "1" ]] && return 0
  [[ -f "/.dockerenv" || -f "/run/.containerenv" ]] && return 0
  if command -v "${CONTAINER_CLI}" >/dev/null 2>&1; then
    return 1
  fi
  return 0
}

# ---------------------------------------------------------------------------
# Host mode: ensure Redis + single long-lived vf-runtime container are up,
# then re-exec this script inside vf-runtime with VF_INSIDE_CONTAINER=1.
# ---------------------------------------------------------------------------
if ! in_container; then
  mkdir -p "${WORKSPACE_DIR}/"{assets,cache_index,projects,audit,run,logs,redis}

  echo "[host 1/3] Ensuring Redis is reachable on port 6379..."
  redis_port_open() {
    python3 -c "import socket; s=socket.socket(); s.settimeout(0.5); r=s.connect_ex(('127.0.0.1', 6379)); s.close(); raise SystemExit(0 if r == 0 else 1)" 2>/dev/null
  }
  if redis_port_open; then
    echo "  -> Redis already listening on 127.0.0.1:6379 (reusing existing instance)."
    # Remove crash-looping vf-redis if someone started it earlier against an occupied port.
    if ${CONTAINER_CLI} ps -a --format '{{.Names}} {{.Status}}' | grep -E '^vf-redis Restarting'; then
      ${CONTAINER_CLI} rm -f vf-redis >/dev/null 2>&1 || true
    fi
  elif ! ${CONTAINER_CLI} ps --format '{{.Names}}' | grep -qx 'vf-redis'; then
    ${CONTAINER_CLI} rm -f vf-redis >/dev/null 2>&1 || true
    ${CONTAINER_CLI} run -d --name vf-redis --net=host --restart=always \
      -v "${WORKSPACE_DIR}/redis:/data" \
      redis:7-alpine --appendonly yes --dir /data >/dev/null
    sleep 1
  else
    echo "  -> vf-redis already running."
  fi

  echo "[host 2/3] Ensuring persistent runtime container (${RUNTIME_NAME}) is running..."
  if ! ${CONTAINER_CLI} ps --format '{{.Names}}' | grep -qx "${RUNTIME_NAME}"; then
    ${CONTAINER_CLI} rm -f "${RUNTIME_NAME}" >/dev/null 2>&1 || true
    # shellcheck disable=SC2086
    ${CONTAINER_CLI} run -d --name "${RUNTIME_NAME}" --net=host --ipc=host --restart=always \
      ${GPU_FLAG} \
      -v /bmcp:/bmcp \
      -w "${APP_DIR}" \
      "${BASE_IMAGE}" \
      sleep infinity >/dev/null
    sleep 1
  else
    echo "  -> ${RUNTIME_NAME} already running."
  fi

  echo "[host 3/3] Starting services inside ${RUNTIME_NAME}..."
  # VF_WAN22_LORA_PATH / VF_H3_EXEC_MODE / VF_BIREFNET_DIR are model-path settings read
  # by the workers inside the container; they are forwarded so the host's values apply.
  EXEC_ENV=(
    -e "VF_INSIDE_CONTAINER=1"
    -e "VF_APP_DIR=${APP_DIR}"
    -e "VF_WORKSPACE_DIR=${WORKSPACE_DIR}"
    -e "VF_MODELS_DIR=${MODELS_DIR}"
    -e "VF_PORT=${PORT}"
    -e "VF_START_WORKERS=${START_WORKERS}"
    -e "VF_SKIP_PIP=${SKIP_PIP}"
    -e "VF_PYDEPS_DIR=${VF_PYDEPS_DIR:-}"
    -e "REDIS_URL=${REDIS_URL:-redis://127.0.0.1:6379/0}"
    -e "VF_API_TOKEN=${VF_API_TOKEN:-}"
    -e "VF_API_TOKENS=${VF_API_TOKENS:-}"
    -e "VF_PUBLIC_BASE_URL=${VF_PUBLIC_BASE_URL:-}"
    -e "VF_TRUSTED_PROXIES=${VF_TRUSTED_PROXIES:-}"
    -e "VF_ALLOW_INSECURE=${VF_ALLOW_INSECURE:-}"
    -e "VF_WAN22_LORA_PATH=${VF_WAN22_LORA_PATH:-}"
    -e "VF_H3_EXEC_MODE=${VF_H3_EXEC_MODE:-}"
    -e "VF_BIREFNET_DIR=${VF_BIREFNET_DIR:-}"
  )
  if [[ -n "${PROFILE}" ]]; then
    EXEC_ENV+=(-e "VF_POOL_PROFILE=${PROFILE}")
  fi
  exec ${CONTAINER_CLI} exec "${EXEC_ENV[@]}" "${RUNTIME_NAME}" bash "${APP_DIR}/start_bare.sh"
fi

# ---------------------------------------------------------------------------
# Inside-container mode: safe incremental pip install + nohup gateway + 16 workers
# ---------------------------------------------------------------------------
mkdir -p "${WORKSPACE_DIR}/"{assets,cache_index,projects,audit,run,logs}
cd "${APP_DIR}"

if [[ "${SKIP_PIP}" != "1" ]]; then
  echo "[1/4] Checking & incrementally installing lightweight Python glue deps (protecting CUDA/vendor stack)..."
  CONSTRAINT_FILE="${RUN_DIR}/protected_packages.txt"
  python3 - <<'PY' "${CONSTRAINT_FILE}"
import importlib.metadata as md
import sys

protected = [
    "torch", "torchvision", "torchaudio", "triton",
    "flash-attn", "flash_attn",
    "sglang", "vllm",
    "diffusers", "transformers", "peft", "accelerate", "safetensors",
    "numpy", "scipy",
    "sail", "xformers", "sageattention", "ltx-kernels",
]
seen = {}
for dist in md.distributions():
    name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
    for target in protected:
        t_norm = target.lower().replace("_", "-")
        if name == t_norm:
            seen[dist.metadata["Name"]] = dist.version

with open(sys.argv[1], "w", encoding="utf-8") as f:
    for pkg, ver in sorted(seen.items()):
        f.write(f"{pkg}=={ver}\n")
print(f"  -> Locked {len(seen)} protected packages in {sys.argv[1]}")
PY

  # Only install packages from requirements.txt that are NOT already importable.
  MISSING_FILE="${RUN_DIR}/missing_requirements.txt"
  python3 - <<'PY' "${APP_DIR}/requirements.txt" "${MISSING_FILE}"
import importlib.metadata as md
import re, sys

installed = {(d.metadata.get("Name") or "").lower().replace("_", "-") for d in md.distributions()}
forbidden = {"torch", "torchvision", "torchaudio", "flash-attn", "sglang", "vllm", "xformers", "sageattention", "ltx-kernels"}
missing = []
for raw in open(sys.argv[1], encoding="utf-8"):
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    pkg = re.split(r"[<>=!~\[\s]", line, maxsplit=1)[0].lower().replace("_", "-")
    if pkg in forbidden:
        raise SystemExit(f"RED LINE VIOLATION: forbidden package '{pkg}' in requirements.txt")
    if pkg not in installed:
        missing.append(line)

with open(sys.argv[2], "w", encoding="utf-8") as f:
    for item in missing:
        f.write(item + "\n")
print(f"  -> Missing lightweight deps: {missing if missing else 'none'}")
PY

  if [[ -s "${MISSING_FILE}" ]]; then
    # Snapshot versions before install to verify zero unintended upgrades.
    BEFORE_SNAP="${RUN_DIR}/protected_before.txt"
    cp "${CONSTRAINT_FILE}" "${BEFORE_SNAP}"
    pip install --no-cache-dir --upgrade-strategy only-if-needed \
      -c "${CONSTRAINT_FILE}" -r "${MISSING_FILE}"
    echo "  -> Verifying protected packages unchanged..."
    python3 - <<'PY' "${BEFORE_SNAP}"
import importlib.metadata as md
import sys

expected = {}
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.strip()
    if "==" in line:
        k, v = line.split("==", 1)
        expected[k.lower().replace("_", "-")] = v

actual = {(d.metadata.get("Name") or "").lower().replace("_", "-"): d.version for d in md.distributions()}
changed = [(k, v, actual.get(k)) for k, v in expected.items() if actual.get(k) != v]
if changed:
    raise SystemExit(f"ABORT: protected packages changed during pip install: {changed}")
print("  -> Protected CUDA/model packages 100% intact.")
PY
  fi
else
  echo "[1/4] Skipping pip check (VF_SKIP_PIP=1)."
fi

stop_pid_file() {
  local pid_file="$1"
  if [[ -f "${pid_file}" ]]; then
    local pid
    pid="$(cat "${pid_file}" || true)"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
      sleep 0.3
      kill -9 "${pid}" 2>/dev/null || true
    fi
    rm -f "${pid_file}"
  fi
}

echo "[2/4] Starting FastAPI gateway on 0.0.0.0:${PORT} (nohup)..."
stop_pid_file "${RUN_DIR}/gateway.pid"
export VF_CONFIG_PATH="${APP_DIR}/config/pool_config.yaml"
export VF_WORKSPACE_DIR="${WORKSPACE_DIR}"
export VF_MODELS_DIR="${MODELS_DIR}"
export VF_PORT="${PORT}"
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379/0}"
if [[ -n "${PROFILE}" ]]; then
  export VF_POOL_PROFILE="${PROFILE}"
fi
export PYTHONPATH="${APP_DIR}:${PYTHONPATH:-}"
if [[ -n "${VF_PYDEPS_DIR:-}" && -d "${VF_PYDEPS_DIR}" ]]; then
  export PYTHONPATH="${PYTHONPATH}:${VF_PYDEPS_DIR}"
elif [[ -d "/bmcp/pydeps" ]]; then
  export PYTHONPATH="${PYTHONPATH}:/bmcp/pydeps"
elif [[ -d "${APP_DIR}/pydeps" ]]; then
  export PYTHONPATH="${PYTHONPATH}:${APP_DIR}/pydeps"
fi

nohup python3 -m uvicorn gateway.main:app --host 0.0.0.0 --port "${PORT}" \
  >"${LOG_DIR}/gateway.log" 2>&1 </dev/null &
echo $! >"${RUN_DIR}/gateway.pid"
echo "  -> gateway PID $(cat "${RUN_DIR}/gateway.pid") | log: ${LOG_DIR}/gateway.log"

if [[ "${START_WORKERS}" != "1" ]]; then
  echo "[3/4] Skipping workers (VF_START_WORKERS=${START_WORKERS})."
  echo "[4/4] Ready: curl http://127.0.0.1:${PORT}/v1/system/status | Dashboard: http://127.0.0.1:${PORT}/dashboard"
  exit 0
fi

echo "[3/4] Starting 16 single-GPU worker processes with CUDA_VISIBLE_DEVICES={i}..."
python3 - <<'PY' "${VF_CONFIG_PATH}" "${PROFILE}" | while read -r GPU_ID POOL WORKER_SCRIPT; do
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
profile = sys.argv[2] or cfg["active_profile"]
pools = cfg["pools"]
for card in cfg["profiles"][profile]["cards"]:
    pool = card["pool"]
    print(card["gpu_id"], pool, pools[pool]["worker_script"])
PY
  PID_FILE="${RUN_DIR}/worker_gpu${GPU_ID}.pid"
  LOG_FILE="${LOG_DIR}/worker_gpu${GPU_ID}.log"
  stop_pid_file "${PID_FILE}"

  if [[ ! -f "${APP_DIR}/${WORKER_SCRIPT}" ]]; then
    echo "  [WARN] ${WORKER_SCRIPT} missing, skipping GPU ${GPU_ID}"
    continue
  fi

  WORKER_PYTHONPATH="${PYTHONPATH}"
  if [[ "${POOL}" == "audio" && -d "/bmcp/pydeps_tts" ]]; then
    # Isolate transformers==4.57.3 solely for Qwen3-TTS without touching base image transformers 5.x.
    WORKER_PYTHONPATH="/bmcp/pydeps_tts:${PYTHONPATH}"
  fi

  CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONPATH="${WORKER_PYTHONPATH}" nohup python3 "${APP_DIR}/${WORKER_SCRIPT}" \
    --gpu-id "${GPU_ID}" \
    --pool "${POOL}" \
    >"${LOG_FILE}" 2>&1 </dev/null &
  echo $! >"${PID_FILE}"
  echo "  -> GPU ${GPU_ID} (${POOL}): PID $(cat "${PID_FILE}") | log: ${LOG_FILE}"
done

echo "[4/4] All processes launched!"
echo "  Health:    curl http://127.0.0.1:${PORT}/healthz"
echo "  Status:    curl http://127.0.0.1:${PORT}/v1/system/status"
echo "  Dashboard: http://<server-ip>:${PORT}/dashboard"
echo "  Monitor:   python3 ${APP_DIR}/scripts/monitor.py --watch 2"
