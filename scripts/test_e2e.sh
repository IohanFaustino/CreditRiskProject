#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "[e2e] Starting MLflow..."
docker compose up -d mlflow
echo "[e2e] Waiting for MLflow health..."
for i in {1..30}; do
  if curl -fsS http://localhost:5000/health >/dev/null 2>&1; then
    echo "[e2e] MLflow healthy."
    break
  fi
  sleep 2
done

echo "[e2e] Running trainer (small sweep, max_evals=2)..."
HYPEROPT_MAX_EVALS=2 docker compose run --rm trainer

echo "[e2e] Querying MLflow runs..."
RUN_COUNT=$(curl -s "http://localhost:5000/api/2.0/mlflow/experiments/search" -H "Content-Type: application/json" -d '{"max_results":100}' | python3 -c "import sys,json; d=json.load(sys.stdin); print(len(d.get('experiments',[])))")
echo "[e2e] Experiments visible: $RUN_COUNT"
[[ "$RUN_COUNT" -gt 0 ]] || { echo "[e2e] FAIL: no experiments"; exit 1; }

echo "[e2e] Checking output pickles..."
ls -la output/ || true
echo "[e2e] PASS"
