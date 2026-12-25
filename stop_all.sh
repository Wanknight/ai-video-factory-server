#!/usr/bin/env bash
# Stop and remove Video Factory worker, gateway, and Redis containers.
set -euo pipefail

CONTAINER_CLI="${CONTAINER_CLI:-nerdctl}"
STOP_REDIS="${VF_STOP_REDIS:-1}"

echo "Stopping worker containers..."
for i in $(seq 0 15); do
  ${CONTAINER_CLI} rm -f "vf-worker-gpu${i}" >/dev/null 2>&1 || true
done

echo "Stopping gateway container..."
${CONTAINER_CLI} rm -f vf-gateway >/dev/null 2>&1 || true

if [[ "${STOP_REDIS}" == "1" ]]; then
  echo "Stopping Redis container..."
  ${CONTAINER_CLI} rm -f vf-redis >/dev/null 2>&1 || true
fi

echo "All Video Factory containers stopped."
