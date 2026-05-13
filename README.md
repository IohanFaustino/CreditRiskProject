# Credit-Risk Default Classifier

## Overview
Dockerized pipeline that trains a credit-risk default classifier using XGBoost and Random Forest with hyperparameter tuning via Hyperopt. All runs are tracked in MLflow.

## Prerequisites
- Docker 26+
- NVIDIA Container Toolkit 1.17+
- NVIDIA driver 535+ (CUDA 12.4 runtime)
- `input/Credit_Risk_Dataset.xlsx` present in project root

## Quick start
```bash
cp .env.example .env
docker compose build
docker compose up -d mlflow
docker compose run --rm trainer
```

## MLflow UI
Open http://localhost:5000 in your browser.

## CPU-only mode
Set `USE_GPU=0` in `.env` before running.

## Tune sweep
Control the number of Hyperopt evaluations:
```bash
HYPEROPT_MAX_EVALS=N docker compose run --rm trainer
```

## Smoke tests
```bash
# CPU smoke test (~5 s)
docker compose run --rm trainer python /app/scripts/smoke_cpu.py

# GPU smoke test (requires CUDA)
docker compose run --rm trainer python /app/scripts/smoke_gpu.py

# Full end-to-end test
bash scripts/test_e2e.sh
```

## Outputs
| Path | Description |
|------|-------------|
| `output/xgboost_model.pkl` | Trained XGBoost model |
| `output/RandomForest_model.pkl` | Trained Random Forest model |
| `mlruns/` | MLflow experiment artifacts and metrics |

## Teardown
```bash
# Stop containers, keep volumes
docker compose down

# Wipe everything (containers + volumes + local artifacts)
docker compose down -v && rm -rf mlruns output
```

## Troubleshooting

| Problem | Fix |
|---------|-----|
| GPU not detected | Verify `nvidia-smi` works on host; ensure NVIDIA Container Toolkit is installed and Docker daemon restarted after install. Set `USE_GPU=0` to fall back to CPU. |
| MLflow port 5000 in use | Change the host port in `docker-compose.yml` (e.g. `"5001:5000"`) and update `MLFLOW_TRACKING_URI` in `.env`. |
| Excel file missing | Download `Credit_Risk_Dataset.xlsx` and place it at `input/Credit_Risk_Dataset.xlsx` relative to the project root. |
