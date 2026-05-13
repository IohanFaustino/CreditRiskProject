import time

import mlflow
import mlflow.xgboost
import numpy as np
import xgboost as xgb
from hyperopt import STATUS_OK
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV

from src.compute import nested_n_jobs


def train_model_xgboost(
    params: dict,
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    use_gpu: bool = False,
) -> dict:
    """Train an XGBClassifier for one hyperopt trial; logs to MLflow.

    Args:
        params: Hyperopt-sampled hyperparameter dict.
        train_x: Training features.
        train_y: Training labels.
        test_x: Test features.
        test_y: Test labels.
        use_gpu: Use CUDA device when True.

    Returns:
        Hyperopt-compatible dict with ``status`` and ``loss`` (MAE).
    """
    start_time = time.time()

    # XGBClassifier expects hyperparams as **kwargs, not params=dict
    model = xgb.XGBClassifier(
        **params,
        n_estimators=200,
        tree_method="hist",
        device="cuda" if use_gpu else "cpu",
    )

    with mlflow.start_run(nested=True):
        mlflow.log_params(params)

        model.fit(train_x, train_y)
        run_time = time.time() - start_time

        predictions = model.predict(test_x)
        mae = mean_absolute_error(test_y, predictions)
        accuracy = accuracy_score(test_y, predictions)
        f1 = f1_score(test_y, predictions, average="weighted")

        mlflow.log_metrics(
            {"mae": mae, "accuracy": accuracy, "f1": f1, "run_time_s": run_time}
        )
        mlflow.xgboost.log_model(model, "model")

    return {"status": STATUS_OK, "loss": mae}


def random_forest_classifier_grid_search(
    param_grid: dict,
    x_train: np.ndarray,
    y_train: np.ndarray,
) -> dict:
    """Grid-search a RandomForestClassifier; logs best params to MLflow.

    Args:
        param_grid: Parameter grid for GridSearchCV.
        x_train: Training features.
        y_train: Training labels.

    Returns:
        Best parameters dict from GridSearchCV.
    """
    outer_jobs, inner_jobs = nested_n_jobs()
    rf = RandomForestClassifier(n_jobs=inner_jobs)
    grid_search = GridSearchCV(
        rf, param_grid, cv=2, scoring="accuracy", n_jobs=outer_jobs, verbose=1
    )
    grid_search.fit(x_train, y_train)

    mlflow.log_params(
        {f"rf_best_{k}": v for k, v in grid_search.best_params_.items()}
    )
    mlflow.log_metric("rf_best_cv_accuracy", grid_search.best_score_)

    return grid_search.best_params_
