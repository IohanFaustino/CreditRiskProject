"""Credit-risk loan-default ML pipeline.

Run as:
    python -m src.pipeline

All configuration is via environment variables (see defaults below).
"""

import os
import pickle
import warnings
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from hyperopt import fmin, hp, tpe
from hyperopt.pyll import scope
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import train_test_split

from src.eda import (
    Feature_Distributions_Histogram,
    correlation_heatmap,
    drop_columns,
    fix_imbalance_using_oversamping,
    perform_ordinal_encoding,
    plot_pairwise_scatter,
    replace_null_values_with_a_value,
    unique_values_each_column,
)
from src.compute import optimal_n_jobs
from src.machine_learning import (
    random_forest_classifier_grid_search,
    train_model_xgboost,
)
from src.setup import read_excel_data

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Environment-variable configuration
# ---------------------------------------------------------------------------
DATA_PATH: str = os.getenv("DATA_PATH", "/app/notebooks/input/Credit_Risk_Dataset.xlsx")
OUTPUT_DIR: Path = Path(os.getenv("OUTPUT_DIR", "/app/output"))
MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MLFLOW_EXPERIMENT_NAME: str = os.getenv(
    "MLFLOW_EXPERIMENT_NAME", "credit_risk_default"
)
USE_GPU: bool = os.getenv("USE_GPU", "1") == "1"
HYPEROPT_MAX_EVALS: int = int(os.getenv("HYPEROPT_MAX_EVALS", "15"))
RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))
RUN_EDA: bool = os.getenv("RUN_EDA", "0") == "1"


# ---------------------------------------------------------------------------
# Hyperopt search space
# ---------------------------------------------------------------------------
SEARCH_SPACE: dict = {
    "learning_rate": hp.loguniform("learning_rate", -7, 0),
    "max_depth": scope.int(hp.uniform("max_depth", 1, 100)),
    "min_child_weight": hp.loguniform("min_child_weight", -2, 3),
    "subsample": hp.uniform("subsample", 0.5, 1),
    "colsample_bytree": hp.uniform("colsample_bytree", 0.5, 1),
    "gamma": hp.loguniform("gamma", -10, 10),
    "alpha": hp.loguniform("alpha", -10, 10),
    "lambda": hp.loguniform("lambda", -10, 10),
    "objective": "binary:logistic",
    "eval_metric": "error",
    "seed": RANDOM_SEED,
}

RF_PARAM_GRID: dict = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5, 10],
}


def load_and_merge_data(path: str) -> pd.DataFrame:
    """Load the four Excel sheets and merge them on User_id.

    Args:
        path: Path to the Excel workbook.

    Returns:
        Merged DataFrame.
    """
    sheet_names = [
        "loan_information",
        "Employment",
        "Personal_information",
        "Other_information",
    ]
    dfs = read_excel_data(path, sheet_names)
    loan_information, employment, personal_information, other_information = dfs

    merged = pd.merge(loan_information, employment, left_on="User_id", right_on="User id")
    merged = pd.merge(merged, personal_information, left_on="User_id", right_on="User id")
    merged = pd.merge(merged, other_information, left_on="User_id", right_on="User_id")
    return merged


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and feature-engineer the raw merged DataFrame.

    Args:
        df: Raw merged DataFrame.

    Returns:
        Cleaned DataFrame ready for encoding.
    """
    # Inspect (non-plotting)
    unique_values_each_column(df)

    # Drop unnecessary columns
    columns_to_drop = [
        "Industry",
        "User_id",
        "User id_x",
        "User id_y",
        "Pincode",
        "Role",
    ]
    df = drop_columns(df, columns_to_drop)

    # Drop rows where Work Experience is missing
    df = df.dropna(subset=["Work Experience"])

    # ----- Fix null-fill bug from original: 3 separate calls -----
    df = replace_null_values_with_a_value(
        df, ["Social Profile", "Is_verified", "Married", "Employmet type"], "missing"
    )
    df["amount_missing"] = np.where(df["Amount"].isnull(), 1, 0)
    df = replace_null_values_with_a_value(df, ["Amount"], -1000)
    df = replace_null_values_with_a_value(df, ["Tier of Employment"], "Z")

    if RUN_EDA:
        correlation_heatmap(df)
        plot_pairwise_scatter(df)
        Feature_Distributions_Histogram(df)

    return df


def encode_data(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot and ordinal encode categorical features.

    Args:
        df: Cleaned DataFrame.

    Returns:
        Fully encoded DataFrame.
    """
    categorical_features = [
        "Gender",
        "Married",
        "Home",
        "Social Profile",
        "Loan Category",
        "Employmet type",
        "Is_verified",
    ]
    data = pd.get_dummies(df, columns=categorical_features)

    ordinal_features = ["Tier of Employment", "Work Experience"]
    data["Work Experience"] = data["Work Experience"].astype(str)

    tier_employment_order = sorted(data["Tier of Employment"].unique().tolist())
    work_experience_order = ["0", "<1", "1-2", "2-3", "3-5", "5-10", "10+"]
    custom_mapping = [tier_employment_order, work_experience_order]

    data = perform_ordinal_encoding(data, ordinal_features, custom_mapping)
    return data


def run_xgb_sweep(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    test_x: pd.DataFrame,
    test_y: pd.Series,
    parent_run: mlflow.ActiveRun,
) -> dict:
    """Run hyperopt sweep for XGBoost inside a parent MLflow run.

    Args:
        train_x: Training features.
        train_y: Training labels.
        test_x: Test features.
        test_y: Test labels.
        parent_run: Active parent MLflow run (for context).

    Returns:
        Best hyperparameters dict from fmin.
    """
    best_params = fmin(
        fn=lambda params: train_model_xgboost(
            params, train_x, train_y, test_x, test_y, use_gpu=USE_GPU
        ),
        space=SEARCH_SPACE,
        algo=tpe.suggest,
        max_evals=HYPEROPT_MAX_EVALS,
        rstate=np.random.default_rng(RANDOM_SEED),
    )
    return best_params


def train_final_xgb(
    best_params: dict,
    train_x: pd.DataFrame,
    train_y: pd.Series,
    test_x: pd.DataFrame,
    test_y: pd.Series,
    output_dir: Path,
) -> None:
    """Train the final XGBoost model with best params, evaluate, and persist.

    Args:
        best_params: Best hyperparameters from hyperopt sweep.
        train_x: Training features.
        train_y: Training labels.
        test_x: Test features.
        test_y: Test labels.
        output_dir: Directory to save model pickle and artifacts.
    """
    # max_depth comes out of hyperopt as float; cast to int
    if "max_depth" in best_params:
        best_params["max_depth"] = int(best_params["max_depth"])

    final_model = xgb.XGBClassifier(
        **best_params,
        n_estimators=200,
        tree_method="hist",
        device="cuda" if USE_GPU else "cpu",
        random_state=RANDOM_SEED,
        enable_categorical=True,
    )
    final_model.fit(train_x, train_y)
    y_pred = final_model.predict(test_x)

    mae = mean_absolute_error(test_y, y_pred)
    accuracy = accuracy_score(test_y, y_pred)
    f1 = f1_score(test_y, y_pred, average="weighted")
    report = classification_report(test_y, y_pred, output_dict=True)

    mlflow.log_params({f"final_xgb_{k}": v for k, v in best_params.items()})
    mlflow.log_metrics({"final_xgb_mae": mae, "final_xgb_accuracy": accuracy, "final_xgb_f1": f1})

    # Log classification report as a text artifact
    report_path = output_dir / "xgb_classification_report.txt"
    report_path.write_text(classification_report(test_y, y_pred))
    mlflow.log_artifact(str(report_path))

    # Log confusion matrix as text artifact
    cm = confusion_matrix(test_y, y_pred)
    cm_path = output_dir / "xgb_confusion_matrix.txt"
    cm_path.write_text(np.array2string(cm))
    mlflow.log_artifact(str(cm_path))

    model_path = output_dir / "xgboost_model.pkl"
    with open(model_path, "wb") as fh:
        pickle.dump(final_model, fh)
    mlflow.log_artifact(str(model_path))

    print("Classification Report (XGBoost):")
    print(classification_report(test_y, y_pred))
    print("Confusion Matrix:")
    print(cm)


def train_final_rf(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    test_x: pd.DataFrame,
    test_y: pd.Series,
    output_dir: Path,
) -> None:
    """Run RandomForest grid search, evaluate, and persist the best model.

    Args:
        train_x: Training features.
        train_y: Training labels.
        test_x: Test features.
        test_y: Test labels.
        output_dir: Directory to save model pickle.
    """
    best_parameters = random_forest_classifier_grid_search(RF_PARAM_GRID, train_x, train_y)

    final_model = RandomForestClassifier(
        max_depth=best_parameters["max_depth"],
        min_samples_split=best_parameters["min_samples_split"],
        n_estimators=best_parameters["n_estimators"],
        random_state=RANDOM_SEED,
        n_jobs=optimal_n_jobs(),
    )
    final_model.fit(train_x, train_y)
    y_pred = final_model.predict(test_x)

    mae = mean_absolute_error(test_y, y_pred)
    accuracy = accuracy_score(test_y, y_pred)
    f1 = f1_score(test_y, y_pred, average="weighted")

    mlflow.log_metrics({"rf_final_mae": mae, "rf_final_accuracy": accuracy, "rf_final_f1": f1})

    model_path = output_dir / "RandomForest_model.pkl"
    with open(model_path, "wb") as fh:
        pickle.dump(final_model, fh)
    mlflow.log_artifact(str(model_path))

    print("Classification Report (Random Forest):")
    print(classification_report(test_y, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(test_y, y_pred))


def main() -> None:
    """Execute the full credit-risk ML pipeline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # MLflow setup
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    mlflow.xgboost.autolog(log_models=False)

    # ------------------------------------------------------------------
    # Data loading and preparation
    # ------------------------------------------------------------------
    df = load_and_merge_data(DATA_PATH)
    df = prepare_data(df)
    data = encode_data(df)

    X, y = fix_imbalance_using_oversamping(data, "Defaulter")

    train_x, test_x, train_y, test_y = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    # ------------------------------------------------------------------
    # XGBoost hyperopt sweep
    # ------------------------------------------------------------------
    with mlflow.start_run(run_name="xgb_hyperopt_sweep") as parent_run:
        mlflow.log_params(
            {
                "dataset_rows": X.shape[0],
                "dataset_cols": X.shape[1],
                "hyperopt_max_evals": HYPEROPT_MAX_EVALS,
                "random_seed": RANDOM_SEED,
                "use_gpu": USE_GPU,
            }
        )
        target_balance = y.value_counts().to_dict()
        mlflow.log_metrics(
            {f"class_{k}_count": int(v) for k, v in target_balance.items()}
        )

        best_params = run_xgb_sweep(train_x, train_y, test_x, test_y, parent_run)
        print("Best hyperopt params:", best_params)

        train_final_xgb(best_params, train_x, train_y, test_x, test_y, OUTPUT_DIR)

    # ------------------------------------------------------------------
    # Random Forest grid search
    # ------------------------------------------------------------------
    with mlflow.start_run(run_name="rf_grid_search"):
        train_final_rf(train_x, train_y, test_x, test_y, OUTPUT_DIR)


if __name__ == "__main__":
    main()
