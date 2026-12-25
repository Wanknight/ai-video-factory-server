#!/usr/bin/env bash
# Zero-build shutdown script for processes started by start_bare.sh.
# Stops 16 GPU workers + FastAPI gateway gracefully.
# Set VF_REMOVE_CONTAINER=1 to also remove vf-runtime (and VF_STOP_REDIS=1 for vf-redis).
set -euo pipefail

APP_DIR="${VF_APP_DIR:-/bmcp/app}"
WORKSPACE_DIR="${VF_WORKSPACE_DIR:-/bmcp/workspace}"
RUNTIME_NAME="${VF_RUNTIME_NAME:-vf-runtime}"
CONTAINER_CLI="${CONTAINER_CLI:-nerdctl}"
REMOVE_CONTAINER="${VF_REMOVE_CONTAINER:-0}"
STOP_REDIS="${VF_STOP_REDIS:-0}"
INSIDE_MODE="${VF_INSIDE_CONTAINER:-0}"
RUN_DIR="${WORKSPACE_DIR}/run"

in_container() {
  [[ "${INSIDE_MODE}" == "1" ]] && return 0
  [[ -f "/.dockerenv" || -f "/run/.containerenv" ]] && return 0
  if command -v "${CONTAINER_CLI}" >/dev/null 2>&1; then
    return 1
  fi
  return 0
}

stop_pid_file() {
  local pid_file="$1"
  local label="$2"
  if [[ -f "${pid_file}" ]]; then
    local pid
    pid="$(cat "${pid_file}" || true)"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      echo "  -> Stopping ${label} (PID ${pid})"
      kill -TERM "${pid}" 2>/dev/null || true
      for _ in $(seq 1 10); do
        kill -0 "${pid}" 2>/dev/null || break
        sleep 0.3
      done
      kill -9 "${pid}" 2>/dev/null || true
    fi
    rm -f "${pid_file}"
  fi
}

if ! in_container; then
  if ${CONTAINER_CLI} ps --format '{{.Names}}' | grep -qx "${RUNTIME_NAME}"; then
    ${CONTAINER_CLI} exec \
      -e "VF_INSIDE_CONTAINER=1" \
      -e "VF_APP_DIR=${APP_DIR}" \
      -e "VF_WORKSPACE_DIR=${WORKSPACE_DIR}" \
      "${RUNTIME_NAME}" bash "${APP_DIR}/stop_bare.sh"
  else
    echo "${RUNTIME_NAME} is not running."
  fi

  if [[ "${REMOVE_CONTAINER}" == "1" ]]; then
    echo "Removing container ${RUNTIME_NAME}..."
    ${CONTAINER_CLI} rm -f "${RUNTIME_NAME}" >/dev/null 2>&1 || true
  fi
  if [[ "${STOP_REDIS}" == "1" ]]; then
    echo "Stopping Redis container vf-redis..."
    ${CONTAINER_CLI} rm -f vf-redis >/dev/null 2>&1 || true
  fi
  echo "Done."
  exit 0
fi

echo "Stopping 16 GPU workers..."
for i in $(seq 0 15); do
  stop_pid_file "${RUN_DIR}/worker_gpu${i}.pid" "worker_gpu${i}"
done

echo "Stopping FastAPI gateway..."
stop_pid_file "${RUN_DIR}/gateway.pid" "gateway"

echo "All bare-run processes stopped."
