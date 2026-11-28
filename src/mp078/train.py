from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mp078.cleaning import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    clean_training_data,
    compute_file_sha256,
    split_features_and_target,
)
from mp078.mlflow_tracking import (
    configure_mlflow,
    log_experiment_run,
    register_champion_model,
)


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load project configuration from params.yaml using yaml.safe_load."""
    path = Path(params_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn preprocessor for numerical and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(estimator: Any) -> Pipeline:
    """Combine preprocessing and a regression estimator into one pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", estimator),
        ]
    )


def get_model_configs(random_state: int = 42) -> list[dict[str, Any]]:
    """Return candidate scikit-learn regression configurations for Stage 2."""
    return [
        {
            "name": "ridge_regression",
            "estimator": Ridge(alpha=1.0),
            "params": {
                "model_family": "Ridge",
                "alpha": 1.0,
            },
        },
        {
            "name": "random_forest",
            "estimator": RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            ),
            "params": {
                "model_family": "RandomForestRegressor",
                "n_estimators": 200,
                "max_depth": 12,
                "min_samples_leaf": 2,
                "random_state": random_state,
            },
        },
        {
            "name": "gradient_boosting",
            "estimator": GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=random_state,
            ),
            "params": {
                "model_family": "GradientBoostingRegressor",
                "n_estimators": 200,
                "learning_rate": 0.05,
                "max_depth": 3,
                "random_state": random_state,
            },
        },
        {
            "name": "extra_trees",
            "estimator": ExtraTreesRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            ),
            "params": {
                "model_family": "ExtraTreesRegressor",
                "n_estimators": 200,
                "max_depth": 12,
                "min_samples_leaf": 2,
                "random_state": random_state,
            },
        },
    ]


def evaluate_candidate(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv_folds: int = 5,
) -> dict[str, float]:
    """Evaluate a regressor pipeline using cross-validation and a held-out split."""
    pipeline = build_pipeline(clone(estimator))

    cv_scores = cross_val_score(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv_folds,
        scoring="neg_mean_absolute_error",
    )
    cv_mae = float(-np.mean(cv_scores))

    pipeline.fit(X_train, y_train)
    train_preds = pipeline.predict(X_train)
    val_preds = pipeline.predict(X_val)

    return {
        "val_mae": float(mean_absolute_error(y_val, val_preds)),
        "cv_mae": cv_mae,
        "train_mae": float(mean_absolute_error(y_train, train_preds)),
        "val_rmse": float(root_mean_squared_error(y_val, val_preds)),
        "val_r2": float(r2_score(y_val, val_preds)),
    }


def save_model(model: Pipeline, output_path: str | Path) -> Path:
    """Persist a trained pipeline artifact to disk for Stage 3 integration."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_saved_model(model_path: str | Path = "models/model.joblib") -> Pipeline:
    """Load the saved scikit-learn pipeline artifact."""
    return joblib.load(model_path)


def run_training(
    params_path: str | Path = "params.yaml",
    model_configs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Execute Stage 2 training on cleaned train.csv, track experiments in MLflow,
    register the best v1 model with the 'champion' alias, and save it to disk.
    """
    params = load_params(params_path)
    data_cfg = params["data"]
    train_cfg = params["training"]
    mlflow_cfg = params["mlflow"]

    raw_train_path = Path(data_cfg["raw_train_path"])
    data_sha256 = compute_file_sha256(raw_train_path)

    raw_df = pd.read_csv(raw_train_path)
    cleaned_df = clean_training_data(raw_df)
    X, y = split_features_and_target(cleaned_df)

    test_size = float(train_cfg.get("test_size", 0.2))
    random_state = int(train_cfg.get("random_state", 42))
    cv_folds = int(train_cfg.get("cv_folds", 5))

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    tracking_uri = mlflow_cfg["tracking_uri"]
    experiment_name = mlflow_cfg["experiment_name"]
    registered_model_name = mlflow_cfg["registered_model_name"]
    champion_alias = mlflow_cfg.get("champion_alias", "champion")

    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)

    configs = model_configs or get_model_configs(random_state=random_state)
    results: list[dict[str, Any]] = []

    for cfg in configs:
        metrics = evaluate_candidate(
            estimator=cfg["estimator"],
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            cv_folds=cv_folds,
        )

        # Refit the candidate on all cleaned train.csv rows after out-of-sample evaluation
        # so the saved and registered v1 artifact uses 100% of cleaned training records.
        full_pipeline = build_pipeline(clone(cfg["estimator"]))
        full_pipeline.fit(X, y)

        run_params = {
            **cfg["params"],
            "test_size": test_size,
            "random_state": random_state,
            "cv_folds": cv_folds,
            "train_split_rows": len(X_train),
            "val_split_rows": len(X_val),
            "total_cleaned_rows": len(X),
            "feature_count": X.shape[1],
            "refit_on_full_cleaned_train": True,
        }

        run_id, model_uri = log_experiment_run(
            run_name=cfg["name"],
            data_sha256=data_sha256,
            params=run_params,
            metrics=metrics,
            model=full_pipeline,
            input_example=X.iloc[:5],
        )

        results.append(
            {
                "name": cfg["name"],
                "run_id": run_id,
                "model_uri": model_uri,
                "metrics": metrics,
                "pipeline": full_pipeline,
            }
        )

    best_result = min(results, key=lambda item: item["metrics"]["val_mae"])

    registered_version = register_champion_model(
        tracking_uri=tracking_uri,
        model_uri=best_result["model_uri"],
        registered_model_name=registered_model_name,
        alias=champion_alias,
    )

    saved_path = save_model(
        best_result["pipeline"],
        output_path=train_cfg["model_output_path"],
    )

    return {
        "data_sha256": data_sha256,
        "experiment_name": experiment_name,
        "registered_model_name": registered_model_name,
        "registered_version": registered_version,
        "champion_alias": champion_alias,
        "model_output_path": str(saved_path),
        "best_run": {
            "name": best_result["name"],
            "run_id": best_result["run_id"],
            "metrics": best_result["metrics"],
        },
        "results": [
            {
                "name": item["name"],
                "run_id": item["run_id"],
                "metrics": item["metrics"],
            }
            for item in results
        ],
    }


if __name__ == "__main__":
    summary = run_training()
    print(f"data_sha256: {summary['data_sha256']}")
    print(f"Experiment: {summary['experiment_name']}")
    print("\nExperiment Results:")
    for item in summary["results"]:
        m = item["metrics"]
        print(
            f"  - {item['name']:20s} | run_id={item['run_id']} | "
            f"val_mae={m['val_mae']:.4f} | cv_mae={m['cv_mae']:.4f} | "
            f"val_rmse={m['val_rmse']:.4f} | val_r2={m['val_r2']:.4f}"
        )
    best = summary["best_run"]
    print(
        f"\nSelected Best Model: {best['name']} "
        f"(val_mae={best['metrics']['val_mae']:.4f}, run_id={best['run_id']})"
    )
    print(
        f"Registered Model: {summary['registered_model_name']} "
        f"version={summary['registered_version']} alias=@{summary['champion_alias']}"
    )
    print(f"Saved artifact: {summary['model_output_path']}")
