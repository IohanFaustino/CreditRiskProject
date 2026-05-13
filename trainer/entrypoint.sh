#!/usr/bin/env bash
set -euo pipefail

echo "[trainer] Starting; USE_GPU=${USE_GPU:-1}"

# GPU pre-flight check
if [[ "${USE_GPU:-1}" == "1" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "[trainer] GPU detected:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  else
    echo "[trainer] WARNING: USE_GPU=1 but nvidia-smi unavailable. Falling back to CPU."
    export USE_GPU=0
  fi
else
  echo "[trainer] CPU mode forced."
fi

# Wait for MLflow if URI set
if [[ -n "${MLFLOW_TRACKING_URI:-}" ]]; then
  echo "[trainer] Waiting for MLflow at ${MLFLOW_TRACKING_URI}..."
  for i in {1..30}; do
    if curl -fsS "${MLFLOW_TRACKING_URI}/health" >/dev/null 2>&1; then
      echo "[trainer] MLflow ready."
      break
    fi
    sleep 2
  done
fi

exec "$@"
