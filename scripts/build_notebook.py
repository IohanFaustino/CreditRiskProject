"""Generate notebooks/data_prep.ipynb from a list of (kind, source) cells."""
from __future__ import annotations
import json
from pathlib import Path

CELLS: list[tuple[str, str]] = [
    ("md", """# Credit Risk — Loan Default Pipeline (Notebook Walkthrough)

Step-by-step counterpart to `src/pipeline.py`. Same logic, broken into cells you can run, inspect, tweak.

**Stack:** pandas, scikit-learn, XGBoost (GPU), Hyperopt, imbalanced-learn, MLflow.

**Outputs:** trained `XGBClassifier` and `RandomForestClassifier`, plus all params/metrics/artifacts in MLflow.

> Run this notebook inside the `risk-jupyter` container — it shares the project's environment, GPU, and `mlruns/` volume with the trainer service.
"""),

    ("md", "## 1. Imports & environment"),

    ("code", """import os, warnings, pickle, time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from hyperopt import STATUS_OK, fmin, hp, tpe
from hyperopt.pyll import scope
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error)
from sklearn.model_selection import GridSearchCV, train_test_split

import mlflow, mlflow.xgboost

from src.eda import (drop_columns, fix_imbalance_using_oversamping,
                     perform_ordinal_encoding,
                     replace_null_values_with_a_value,
                     unique_values_each_column)
from src.setup import read_excel_data

warnings.filterwarnings("ignore")

DATA_PATH = os.environ.get("DATA_PATH", "/app/notebooks/input/Credit_Risk_Dataset.xlsx")
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/app/output"))
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "credit_risk_default")
USE_GPU = os.environ.get("USE_GPU", "1") == "1"
RANDOM_SEED = int(os.environ.get("RANDOM_SEED", "42"))
HYPEROPT_MAX_EVALS = int(os.environ.get("HYPEROPT_MAX_EVALS", "15"))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"DATA_PATH={DATA_PATH}\\nOUTPUT_DIR={OUTPUT_DIR}\\nMLflow={MLFLOW_TRACKING_URI}")
print(f"USE_GPU={USE_GPU}  HYPEROPT_MAX_EVALS={HYPEROPT_MAX_EVALS}  SEED={RANDOM_SEED}")
"""),

    ("md", "## 2. Load Excel sheets and merge on `User_id`"),

    ("code", """sheets = ["loan_information", "Employment", "Personal_information", "Other_information"]
loan, employment, personal, other = read_excel_data(DATA_PATH, sheets)
print({s: df.shape for s, df in zip(sheets, [loan, employment, personal, other])})

df = (loan
      .merge(employment,  left_on="User_id", right_on="User id")
      .merge(personal,    left_on="User_id", right_on="User id")
      .merge(other,       left_on="User_id", right_on="User_id"))
print("merged:", df.shape)
df.head()
"""),

    ("md", "## 3. Inspect — dtypes, nulls, target balance"),

    ("code", """print("dtypes:\\n", df.dtypes, "\\n")
print("nulls:\\n", df.isnull().sum(), "\\n")
print("target balance:\\n", df["Defaulter"].value_counts().to_dict())
unique_values_each_column(df)
"""),

    ("md", """## 4. Clean — drop unused, fill nulls

> The original `data_prep.py` had a bug here: `replace_with` and `columns_to_replace` were reassigned 3 times in a row, then the function was called 3 times — but only the last value pair stuck, so most columns kept their nulls. The cell below uses **3 independent calls** to fix this."""),

    ("code", """drop_columns(df, ["Industry", "User_id", "User id_x", "User id_y", "Pincode", "Role"])
df = df.dropna(subset=["Work Experience"])
df["amount_missing"] = np.where(df["Amount"].isnull(), 1, 0)

df = replace_null_values_with_a_value(
    df, ["Social Profile", "Is_verified", "Married", "Employmet type"], "missing")
df = replace_null_values_with_a_value(df, ["Amount"], -1000)
df = replace_null_values_with_a_value(df, ["Tier of Employment"], "Z")

print("post-clean shape:", df.shape, "  remaining nulls:", df.isnull().sum().sum())
"""),

    ("md", "## 5. Encode — one-hot for nominals, ordinal for tier/experience"),

    ("code", """categorical = ["Gender", "Married", "Home", "Social Profile",
               "Loan Category", "Employmet type", "Is_verified"]
encoded = pd.get_dummies(df, columns=categorical)

encoded["Work Experience"] = encoded["Work Experience"].astype(str)
tier_order = sorted(encoded["Tier of Employment"].unique().tolist())
we_order = ["0", "<1", "1-2", "2-3", "3-5", "5-10", "10+"]

data = perform_ordinal_encoding(
    encoded, ["Tier of Employment", "Work Experience"], [tier_order, we_order])

print("encoded shape:", data.shape)
print("tier_order:", tier_order)
data.dtypes.value_counts()
"""),

    ("md", "## 6. Oversample minority class + train/test split"),

    ("code", """X, y = fix_imbalance_using_oversamping(data, "Defaulter")
print("oversampled:", X.shape, "balance:", y.value_counts().to_dict())

train_x, test_x, train_y, test_y = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED)
print("train:", train_x.shape, "  test:", test_x.shape)
"""),

    ("md", """## 7. MLflow setup

Connects to the `mlflow` service. Open the UI at **http://localhost:5001** to see runs in real time."""),

    ("code", """mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)
mlflow.xgboost.autolog(log_models=False, silent=True)
print("MLflow tracking:", mlflow.get_tracking_uri())
print("experiment:", EXPERIMENT_NAME)
"""),

    ("md", """## 8. XGBoost — Hyperopt sweep on GPU

TPE-driven search over learning rate, depth, regularization. Each trial = one nested MLflow run."""),

    ("code", """search_space = {
    "learning_rate":   hp.loguniform("learning_rate", -7, 0),
    "max_depth":       scope.int(hp.uniform("max_depth", 1, 100)),
    "min_child_weight":hp.loguniform("min_child_weight", -2, 3),
    "subsample":       hp.uniform("subsample", 0.5, 1),
    "colsample_bytree":hp.uniform("colsample_bytree", 0.5, 1),
    "gamma":           hp.loguniform("gamma", -10, 10),
    "alpha":           hp.loguniform("alpha", -10, 10),
    "lambda":          hp.loguniform("lambda", -10, 10),
    "objective":       "binary:logistic",
    "eval_metric":     "error",
    "seed":            123,
}

def trial(params):
    with mlflow.start_run(nested=True):
        mlflow.log_params(params)
        m = xgb.XGBClassifier(
            **params, n_estimators=200,
            tree_method="hist",
            device="cuda" if USE_GPU else "cpu")
        m.fit(train_x, train_y)
        pred = m.predict(test_x)
        mae = mean_absolute_error(test_y, pred)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("accuracy", accuracy_score(test_y, pred))
    return {"status": STATUS_OK, "loss": mae}

with mlflow.start_run(run_name="xgb_hyperopt_sweep_nb"):
    best = fmin(fn=trial, space=search_space, algo=tpe.suggest,
                max_evals=HYPEROPT_MAX_EVALS,
                rstate=np.random.default_rng(RANDOM_SEED))
print("best params:", best)
"""),

    ("md", "## 9. Train final XGBoost on best params, evaluate, save"),

    ("code", """final_xgb = xgb.XGBClassifier(
    max_depth=int(best["max_depth"]),
    learning_rate=best["learning_rate"],
    gamma=best["gamma"],
    subsample=best["subsample"],
    colsample_bytree=best["colsample_bytree"],
    random_state=RANDOM_SEED,
    n_estimators=200,
    tree_method="hist",
    device="cuda" if USE_GPU else "cpu",
)
final_xgb.fit(train_x, train_y)
pred = final_xgb.predict(test_x)

print("Classification Report (XGBoost):\\n", classification_report(test_y, pred))
print("Confusion Matrix:\\n", confusion_matrix(test_y, pred))

with open(OUTPUT_DIR / "xgboost_model.pkl", "wb") as f:
    pickle.dump(final_xgb, f)
print("saved:", OUTPUT_DIR / "xgboost_model.pkl")
"""),

    ("md", """## 10. Random Forest — GridSearchCV with bounded parallelism

Single-level cap from `src.compute.optimal_n_jobs`; nested split via
`nested_n_jobs` so `outer_jobs * inner_jobs` stays inside the budget
(no 28x28 oversubscription). Override with `MAX_JOBS`, `JOBS_FRACTION`,
`JOBS_RESERVE`, `MEM_PER_JOB_GB`."""),

    ("code", """from src.compute import nested_n_jobs, optimal_n_jobs

param_grid = {
    "n_estimators":     [100, 200, 300],
    "max_depth":        [None, 5, 10],
    "min_samples_split":[2, 5, 10],
}

outer_jobs, inner_jobs = nested_n_jobs()
print(f"rf grid: outer={outer_jobs} inner={inner_jobs}")

with mlflow.start_run(run_name="rf_grid_search_nb"):
    rf = RandomForestClassifier(n_jobs=inner_jobs)
    gs = GridSearchCV(rf, param_grid, cv=2, scoring="accuracy", n_jobs=outer_jobs, verbose=1)
    gs.fit(train_x, train_y)
    print("best:", gs.best_params_, "  cv_acc:", gs.best_score_)
    mlflow.log_params({f"rf_best_{k}": v for k, v in gs.best_params_.items()})
    mlflow.log_metric("rf_best_cv_accuracy", gs.best_score_)

    final_rf = RandomForestClassifier(
        **gs.best_params_, random_state=RANDOM_SEED, n_jobs=optimal_n_jobs())
    final_rf.fit(train_x, train_y)
    pred = final_rf.predict(test_x)
    mlflow.log_metric("rf_test_accuracy", accuracy_score(test_y, pred))
    mlflow.log_metric("rf_test_f1", f1_score(test_y, pred, average="weighted"))

print("Classification Report (Random Forest):\\n", classification_report(test_y, pred))
print("Confusion Matrix:\\n", confusion_matrix(test_y, pred))

with open(OUTPUT_DIR / "RandomForest_model.pkl", "wb") as f:
    pickle.dump(final_rf, f)
print("saved:", OUTPUT_DIR / "RandomForest_model.pkl")
"""),

    ("md", """## 11. Done

- Models pickled to `output/`.
- All runs visible at **http://localhost:5001** under experiment `credit_risk_default`.
- To re-run from scratch, restart the kernel and re-execute from cell 1."""),
]


def make_cell(kind: str, src: str) -> dict:
    src_lines = [line + "\n" for line in src.splitlines()]
    if src_lines:
        src_lines[-1] = src_lines[-1].rstrip("\n")
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": src_lines}
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src_lines,
    }


nb = {
    "cells": [make_cell(k, s) for k, s in CELLS],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path(__file__).resolve().parent.parent / "notebooks" / "data_prep.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
