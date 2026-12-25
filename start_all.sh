#!/usr/bin/env bash
# One-click startup for Redis + FastAPI Gateway + 16 single-GPU worker containers.
# Reads card assignments from config/pool_config.yaml (supports `arena` & `prod` profiles).
set -euo pipefail

APP_DIR="${VF_APP_DIR:-/bmcp/app}"
WORKSPACE_DIR="${VF_WORKSPACE_DIR:-/bmcp/workspace}"
MODELS_DIR="${VF_MODELS_DIR:-/bmcp/models}"
IMAGE="${VF_IMAGE:-video-factory:v1}"
PORT="${VF_PORT:-8000}"
PROFILE="${VF_POOL_PROFILE:-}"
START_WORKERS="${VF_START_WORKERS:-1}"
CONTAINER_CLI="${CONTAINER_CLI:-nerdctl}"

mkdir -p "${WORKSPACE_DIR}/"{assets,cache_index,projects,audit}

echo "[1/3] Starting Redis container (vf-redis)..."
if ! ${CONTAINER_CLI} ps --format '{{.Names}}' | grep -qx 'vf-redis'; then
  ${CONTAINER_CLI} rm -f vf-redis >/dev/null 2>&1 || true
  ${CONTAINER_CLI} run -d --name vf-redis --net=host --restart=always \
    -v "${WORKSPACE_DIR}/redis:/data" \
    redis:7-alpine --appendonly yes --dir /data >/dev/null
  sleep 1
fi

echo "[2/3] Starting FastAPI gateway container (vf-gateway) on port ${PORT}..."
${CONTAINER_CLI} rm -f vf-gateway >/dev/null 2>&1 || true
GATEWAY_ENV=(
  -e "REDIS_URL=${REDIS_URL:-redis://127.0.0.1:6379/0}"
  -e "VF_CONFIG_PATH=/bmcp/app/config/pool_config.yaml"
  -e "VF_WORKSPACE_DIR=/bmcp/workspace"
  -e "VF_MODELS_DIR=/bmcp/models"
  -e "VF_PORT=${PORT}"
  -e "VF_API_TOKEN=${VF_API_TOKEN:-}"
  -e "VF_API_TOKENS=${VF_API_TOKENS:-}"
  -e "VF_PUBLIC_BASE_URL=${VF_PUBLIC_BASE_URL:-}"
  -e "VF_TRUSTED_PROXIES=${VF_TRUSTED_PROXIES:-}"
  -e "VF_ALLOW_INSECURE=${VF_ALLOW_INSECURE:-}"
)
if [[ -n "${PROFILE}" ]]; then
  GATEWAY_ENV+=(-e "VF_POOL_PROFILE=${PROFILE}")
fi

${CONTAINER_CLI} run -d --name vf-gateway --net=host --restart=always \
  -v "${APP_DIR}:/bmcp/app" \
  -v "${WORKSPACE_DIR}:/bmcp/workspace" \
  -v "${MODELS_DIR}:/bmcp/models:ro" \
  "${GATEWAY_ENV[@]}" \
  "${IMAGE}" \
  uvicorn gateway.main:app --host 0.0.0.0 --port "${PORT}" >/dev/null

if [[ "${START_WORKERS}" != "1" ]]; then
  echo "[3/3] Skipping worker containers (VF_START_WORKERS=${START_WORKERS})."
  echo "Gateway ready: http://127.0.0.1:${PORT}/v1/system/status | Dashboard: http://127.0.0.1:${PORT}/dashboard"
  exit 0
fi

echo "[3/3] Launching 16 single-GPU worker containers from pool_config.yaml..."
python3 - <<'PY' "${APP_DIR}/config/pool_config.yaml" "${PROFILE}" | while read -r GPU_ID POOL WORKER_SCRIPT; do
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
profile = sys.argv[2] or cfg["active_profile"]
pools = cfg["pools"]
for card in cfg["profiles"][profile]["cards"]:
    pool = card["pool"]
    print(card["gpu_id"], pool, pools[pool]["worker_script"])
PY
  NAME="vf-worker-gpu${GPU_ID}"
  if [[ ! -f "${APP_DIR}/${WORKER_SCRIPT}" ]]; then
    echo "  [WARN] ${WORKER_SCRIPT} not found yet (complete Phase 2 before launching GPU workers). Skipping ${NAME}."
    continue
  fi
  ${CONTAINER_CLI} rm -f "${NAME}" >/dev/null 2>&1 || true
  echo "  -> ${NAME} (pool=${POOL}, script=${WORKER_SCRIPT})"
  ${CONTAINER_CLI} run -d --name "${NAME}" --net=host --restart=always \
    --gpus "device=${GPU_ID}" \
    -e "CUDA_VISIBLE_DEVICES=0" \
    -e "VF_GPU_ID=${GPU_ID}" \
    -e "VF_POOL=${POOL}" \
    -e "REDIS_URL=${REDIS_URL:-redis://127.0.0.1:6379/0}" \
    -e "VF_WORKSPACE_DIR=/bmcp/workspace" \
    -e "VF_MODELS_DIR=/bmcp/models" \
    -e "VF_CONFIG_PATH=/bmcp/app/config/pool_config.yaml" \
    -e "VF_WAN22_LORA_PATH=${VF_WAN22_LORA_PATH:-}" \
    -e "VF_H3_EXEC_MODE=${VF_H3_EXEC_MODE:-}" \
    -e "VF_BIREFNET_DIR=${VF_BIREFNET_DIR:-}" \
    -v "${APP_DIR}:/bmcp/app" \
    -v "${WORKSPACE_DIR}:/bmcp/workspace" \
    -v "${MODELS_DIR}:/bmcp/models:ro" \
    "${IMAGE}" \
    python3 "${WORKER_SCRIPT}" --gpu-id "${GPU_ID}" --pool "${POOL}" >/dev/null
done

echo "Done! Probe: curl http://127.0.0.1:${PORT}/v1/system/status"
