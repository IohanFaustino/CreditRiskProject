# Credit-Risk Loan Default Classifier

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost 3.2](https://img.shields.io/badge/XGBoost-3.2-9C29D5.svg)](https://xgboost.readthedocs.io/)
[![MLflow 2.18](https://img.shields.io/badge/MLflow-2.18-0194E2.svg?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-CUDA%2012.4-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Notebooks: EN + pt-BR](https://img.shields.io/badge/notebooks-EN%20%2B%20pt--BR-brightgreen.svg)](notebooks/version/)

> [🇧🇷 Versão em português](README_pt.md)

> End-to-end pipeline that decides, for each of 143,727 loan applicants, whether the loan is
> likely to default — under a 9.7 : 1 class imbalance and an asymmetric cost regime where a
> missed defaulter costs many multiples of a wrongly rejected creditworthy applicant. Trains
> XGBoost (Hyperopt TPE) and Random Forest (GridSearchCV), tracks every trial in MLflow,
> diagnoses failures via DeepChecks-style weak-segment search, explains per applicant with
> SHAP, and prescribes actionable recourse paths via Anchors + DiCE.

```mermaid
flowchart LR
    accTitle: Six-Notebook Credit-Risk Pipeline
    accDescr: Sequential pipeline from raw Excel ingestion through model training, failure diagnostics, SHAP attribution, and counterfactual recourse, ending in the XGBoost selection.

    nb1["📥 NB1<br/>Data Loading<br/>& Inspection"]
    nb2["🧹 NB2<br/>Cleaning, Encoding<br/>& EDA"]
    nb3["🤖 NB3<br/>Model Training<br/>& Evaluation"]
    nb4["🔍 NB4<br/>Diagnostics &<br/>Failure Analysis"]
    nb5["💡 NB5<br/>SHAP Feature<br/>Attribution"]
    nb6["🔄 NB6<br/>Counterfactual<br/>Recourse"]
    out["✅ Final<br/>Model: XGBoost"]

    nb1 --> nb2 --> nb3 --> nb4 --> nb5 --> nb6 --> out

    classDef setup fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    classDef model fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#7c2d12
    classDef diag  fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef done  fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d

    class nb1,nb2 setup
    class nb3 model
    class nb4,nb5,nb6 diag
    class out done
```

---

## 🎯 Results

Honest test fold (28,745 rows, 9.4 % natural prevalence — no oversampling leakage):

| Metric                  |  XGBoost   | Random Forest | Winner             |
| ----------------------- | ---------: | ------------: | :----------------- |
| Accuracy                | **0.9745** |        0.9594 | XGB                |
| Precision               |     0.8665 |    **0.9138** | RF                 |
| **Recall (Default)**    | **0.8601** |        0.6255 | **XGB · +23 pp**   |
| F1                      | **0.8633** |        0.7426 | XGB                |
| ROC AUC                 | **0.9799** |        0.9575 | XGB                |
| PR AUC                  | **0.9276** |        0.8379 | XGB                |
| Pickle size             |   **4 MB** |     321.6 MB  | XGB · ~80× smaller |
| Fit time (GPU, RTX 3060)|    **3 s** |         6.5 s | XGB                |

**Selected model: XGBoost.** Recall on the default class is the decisive metric in credit risk —
a false negative (funding a future defaulter) carries the dominant cost. The 23-point recall gap
flows directly into the F1 score; XGBoost also leads on every probability-ranking metric and
serializes ~80× smaller. Full leakage-vs-honest comparison lives in
[NB3 §A — Leakage Demonstration](notebooks/version/EN/03_modeling_and_evaluation.ipynb).

---

## 🚀 Quick Start

```bash
git clone https://github.com/IohanFaustino/CreditRiskProject.git
cd CreditRiskProject
cp .env.example .env

# Start MLflow tracking server
docker compose up -d mlflow

# Run the full pipeline (Hyperopt 15 trials + RF GridSearchCV, ~5 min on GPU)
docker compose run --rm trainer

# Inspect results
xdg-open http://localhost:5001               # MLflow UI
docker compose up -d jupyter                 # Notebook server
xdg-open http://localhost:8888/?token=risk   # Open notebooks
```

**CPU-only mode** — drop GPU passthrough:
```bash
docker compose run --rm -e USE_GPU=0 trainer
```

**Quick smoke** — 2 Hyperopt trials instead of 15:
```bash
docker compose run --rm -e HYPEROPT_MAX_EVALS=2 trainer
```

---

## 📚 Notebooks

| #  | Stage                            | English                                                                              | Português (BR)                                                                       |
| -- | -------------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ |
| 1  | Data loading & inspection        | [EN](notebooks/version/EN/01_data_loading_and_inspection.ipynb)                      | [pt](notebooks/version/pt/01_carga_e_inspecao_dos_dados.ipynb)                       |
| 2  | Cleaning, encoding & EDA         | [EN](notebooks/version/EN/02_eda_and_preparation.ipynb)                              | [pt](notebooks/version/pt/02_eda_e_preparacao.ipynb)                                 |
| 3  | Model training & evaluation      | [EN](notebooks/version/EN/03_modeling_and_evaluation.ipynb)                          | [pt](notebooks/version/pt/03_modelagem_e_avaliacao.ipynb)                            |
| 4  | Diagnostics & failure analysis   | [EN](notebooks/version/EN/04_diagnostics_and_failure_analysis.ipynb)                 | [pt](notebooks/version/pt/04_diagnostico_e_analise_de_falhas.ipynb)                  |
| 5  | SHAP feature attribution         | [EN](notebooks/version/EN/05_shap_feature_attribution.ipynb)                         | [pt](notebooks/version/pt/05_atribuicao_de_features_shap.ipynb)                      |
| 6  | Counterfactual recourse          | [EN](notebooks/version/EN/06_counterfactual_recourse.ipynb)                          | [pt](notebooks/version/pt/06_recurso_contrafactual.ipynb)                            |
| ✦  | Summary + final conclusion       | [EN summary](notebooks/version/EN/summary.md) · [conclusion](notebooks/version/EN/07_conclusion.md) | [pt resumo](notebooks/version/pt/00_resumo.md) · [conclusão](notebooks/version/pt/07_conclusao.md) |

---

## 🐳 Services

| Service       | Image                                | Purpose                                  | Port (host)  |
| ------------- | ------------------------------------ | ---------------------------------------- | -----------: |
| `mlflow`      | `risk-mlflow` (py3.12-slim + mlflow) | Tracking server · sqlite + FS artifacts  | **5001** → 5000 |
| `trainer`     | `risk-trainer` (CUDA 12.4 + py3.12)  | Batch run of `src/pipeline.py`           | —            |
| `jupyter`     | `risk-trainer` (same image)          | Interactive notebook server              | **8888**     |

`trainer` and `jupyter` share GPU access via `deploy.resources.reservations.devices`. Both
mount `./mlruns`, `./output`, and `./notebooks/input` so artifacts persist on the host.

---

## 🧰 Stack

| Component             | Version  | Role                                                       |
| --------------------- | -------- | ---------------------------------------------------------- |
| Python                | 3.12     | Pinned for compatibility with Hyperopt 0.2.7               |
| XGBoost               | 3.2.0    | GPU boosting (`device='cuda', tree_method='hist'`)         |
| scikit-learn          | 1.8.0    | Random Forest + `GridSearchCV` (parallel `n_jobs=-1`)      |
| Hyperopt              | 0.2.7    | TPE search over the XGBoost hyperparameter space           |
| imbalanced-learn      | 0.14.1   | `RandomOverSampler` on the training fold only              |
| MLflow                | 2.18.0   | Tracking, autolog, run search, parallel-coordinates plots  |
| SHAP                  | 0.49.1   | TreeExplainer attribution (global + local + per-slice)     |
| Alibi                 | latest   | `AnchorTabular` — sufficient-condition rules               |
| DiCE-ML               | latest   | Counterfactual recourse paths                              |
| pandas + openpyxl     | 2.3 · 3.1| Excel ingestion + tabular ops                              |

---

## 🗂️ Project Structure

```
CreditRiskProject/
├── src/                         # Refactored Python package
│   ├── setup.py                 # read_excel_data
│   ├── eda.py                   # cleaning, encoding, oversampling
│   ├── machine_learning.py      # train_model_xgboost, random_forest_classifier_grid_search
│   └── pipeline.py              # entrypoint — env-driven full sweep
│
├── trainer/                     # Batch trainer image
│   ├── Dockerfile               # CUDA 12.4 + Python 3.12
│   └── entrypoint.sh            # GPU pre-flight, MLflow wait, exec CMD
│
├── mlflow/Dockerfile            # Tracking server (sqlite + FS artifacts)
│
├── notebooks/
│   ├── input/                   # Credit_Risk_Dataset.xlsx (143,727 × 26)
│   └── version/
│       ├── EN/                  # 6 ipynb + summary.md + 07_conclusion.md
│       └── pt/                  # 6 ipynb + 00_resumo.md + 07_conclusao.md
│
├── scripts/                     # smoke_cpu.py, smoke_gpu.py, test_e2e.sh
├── docker-compose.yml           # mlflow · trainer · jupyter
└── .env.example                 # Tunable env vars
```

---

## ⚙️ Environment Variables

| Var                       | Default                                          | Notes                            |
| ------------------------- | ------------------------------------------------ | -------------------------------- |
| `DATA_PATH`               | `/app/notebooks/input/Credit_Risk_Dataset.xlsx`  | Bind-mounted from host           |
| `OUTPUT_DIR`              | `/app/output`                                    | Persisted on host                |
| `MLFLOW_TRACKING_URI`     | `http://mlflow:5000`                             | Container-internal hostname      |
| `MLFLOW_EXPERIMENT_NAME`  | `credit_risk_default`                            |                                  |
| `USE_GPU`                 | `1`                                              | `"0"` forces CPU                 |
| `HYPEROPT_MAX_EVALS`      | `15`                                             | XGBoost sweep size               |
| `RANDOM_SEED`             | `42`                                             |                                  |
| `JUPYTER_TOKEN`           | `risk`                                           | Only consumed by jupyter service |

---

## 🧪 Smoke Tests

```bash
docker compose run --rm trainer python /app/scripts/smoke_cpu.py   # ~5 s
docker compose run --rm trainer python /app/scripts/smoke_gpu.py   # requires CUDA
bash scripts/test_e2e.sh                                            # full pipeline
```

---

## 🚧 Production Gates

The model trained here is the **operational baseline**, not a production scorecard. Four gates
must close before deployment:

1. **Held-out validation fold.** Hyperopt currently scores against the test set. Add a 10 %
   validation split before any production sign-off.
2. **Cost-aware threshold.** The 0.5 cutoff is arbitrary. Derive `t* = c_FP / (c_FP + c_FN)`
   from the asymmetric cost matrix and tune on the PR curve. Expect `t* ≪ 0.5`.
3. **Probability calibration.** Apply Platt scaling or isotonic regression
   (`sklearn.calibration.CalibratedClassifierCV`) before plugging PDs into a Basel-style
   ECL = PD × LGD × EAD calculation.
4. **Drift monitoring + fairness audit.** Attach a PSI / drift detector on incoming feature
   distributions and aggregate SHAP / counterfactual outputs by protected subgroup (gender,
   employment tier, home ownership) before deployment.

---

## 🛠️ Troubleshooting

| Problem                  | Fix                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------- |
| GPU not detected         | Verify `nvidia-smi` works on host. Install NVIDIA Container Toolkit, restart the Docker daemon. Set `USE_GPU=0` to fall back to CPU. |
| Port 5000 already in use | MLflow already runs on host port **5001**. If 5001 is also taken, change the mapping in `docker-compose.yml`. |
| `PermissionError` on `mlruns/` | The trainer runs as UID 1001. Run `sudo chown -R 1001:1001 mlruns output` once on the host. |
| `pkg_resources` deprecation warning from Hyperopt | Harmless. `setuptools` is pinned `>=70,<81` precisely to keep Hyperopt 0.2.7 importable. |

---

## 📖 References

- **Dataset**: `notebooks/input/Credit_Risk_Dataset.xlsx` — 143,727 loan applications across
  four sheets (loan terms · employment · personal · behavioural).
- **Reproducibility**: Every Hyperopt trial logs params + metrics to MLflow under the
  `credit_risk_default` experiment. Run IDs persist in `./mlruns/`.
- **Honest pipeline**: Stratified 80/20 split is applied **before** any oversampling, so the
  test fold never sees duplicated minority rows. The leaky path (oversample before split) is
  retained as a controlled comparison in NB3 §A — the recall delta quantifies the inflation.

---

## 📄 License

[MIT License](LICENSE) — see file for full text.

## 🙏 Acknowledgements

- Original notebook + linear script (`Iohan/data_prep.py`) preserved as historical reference,
  then refactored into the `src/` package with the four known bugs fixed (see the
  `Bugs fixed during refactor` note in `CLAUDE.md`).
- MLflow replaces the Neptune integration from the reference notebook.
- Hardware: NVIDIA RTX 3060 12 GB · driver 595.58.03 · CUDA 13.2 runtime · Debian 13.
