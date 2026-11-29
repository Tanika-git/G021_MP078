import math
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from mp078.cleaning import (
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    clean_features,
    clean_training_data,
)

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_MODEL_NAME = "mp078-bike-price-predictor"
DEFAULT_CHAMPION_ALIAS = "champion"


def calculate_feature_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    num_bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Calculate PSI using the percentile-binning method from P13."""

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if len(expected) == 0 or len(actual) == 0:
        raise ValueError("Expected and actual samples must not be empty.")

    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("PSI samples must contain only finite values.")

    if num_bins < 2:
        raise ValueError("num_bins must be at least 2.")

    # P13: Create percentile-based buckets from reference data.
    edges = np.percentile(
        expected,
        np.linspace(0, 100, num_bins + 1),
    )

    edges[0] = -np.inf
    edges[-1] = np.inf

    # Calculate proportions using separate dataset sizes.
    expected_share = (
        np.histogram(expected, bins=edges)[0] / len(expected)
    )
    actual_share = (
        np.histogram(actual, bins=edges)[0] / len(actual)
    )

    # P13: Prevent zero proportions.
    expected_share = np.clip(expected_share, epsilon, None)
    actual_share = np.clip(actual_share, epsilon, None)

    psi_value = np.sum(
        (actual_share - expected_share)
        * np.log(actual_share / expected_share)
    )

    return float(psi_value)

def compute_dataset_psi(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    features: list[str] = NUMERIC_FEATURES,
    num_bins: int = 10,
    epsilon: float = 1e-6,
) -> dict[str, float]:
    """
    Compute PSI for each specified numeric feature comparing cleaned train to cleaned later.

    Ensures target and leakage columns are excluded.
    """
    psi_scores: dict[str, float] = {}
    for feature in features:
        if feature not in train_df.columns or feature not in later_df.columns:
            raise KeyError(f"Feature '{feature}' not found in both datasets.")
        psi_scores[feature] = calculate_feature_psi(
            expected=train_df[feature],
            actual=later_df[feature],
            num_bins=num_bins,
            epsilon=epsilon,
        )
    return psi_scores


def identify_most_drifted_feature(psi_scores: dict[str, float]) -> str:
    """Identify the feature exhibiting the highest PSI score."""
    if not psi_scores:
        raise ValueError("psi_scores dictionary cannot be empty.")
    return max(psi_scores, key=psi_scores.get)


def load_champion_model_from_mlflow(
    tracking_uri: str = DEFAULT_TRACKING_URI,
    model_name: str = DEFAULT_MODEL_NAME,
    alias: str = DEFAULT_CHAMPION_ALIAS,
) -> tuple[Any, str, str]:
    """
    Load the registered model currently aliased as @champion from MLflow.

    Verifies model version and run ID from the MLflow registry.
    Returns: (loaded_model, version_str, run_id_str)
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    model_version = client.get_model_version_by_alias(name=model_name, alias=alias)
    version = str(model_version.version)
    run_id = str(model_version.run_id)

    model_uri = f"models:/{model_name}@{alias}"
    model = mlflow.sklearn.load_model(model_uri)

    return model, version, run_id


def evaluate_model_by_group(
    model: Any,
    eval_df: pd.DataFrame,
    group_col: str = "city_zone",
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """
    Evaluate model MAE on eval_df overall and sliced by group_col (e.g., city_zone).

    Returns overall MAE, group-wise MAE dictionary, and worst_served_group.
    """
    if target_col not in eval_df.columns:
        raise ValueError(f"Target column '{target_col}' missing from evaluation DataFrame.")
    if group_col not in eval_df.columns:
        raise ValueError(f"Group column '{group_col}' missing from evaluation DataFrame.")

    X = clean_features(eval_df)
    y = pd.to_numeric(eval_df[target_col], errors="coerce")

    preds = model.predict(X)
    overall_mae = float(mean_absolute_error(y, preds))

    group_maes: dict[str, float] = {}
    for group_val in sorted(eval_df[group_col].dropna().unique()):
        mask = eval_df[group_col] == group_val
        if mask.sum() > 0:
            group_maes[str(group_val)] = float(mean_absolute_error(y[mask], preds[mask]))

    worst_group = max(group_maes, key=group_maes.get) if group_maes else None

    return {
        "overall_mae": overall_mae,
        "group_maes": group_maes,
        "worst_served_group": worst_group,
        "sample_count": len(eval_df),
    }


def run_monitoring_report(
    train_path: str | Path = "data/raw/train.csv",
    later_path: str | Path = "data/raw/later.csv",
    tracking_uri: str = DEFAULT_TRACKING_URI,
    model_name: str = DEFAULT_MODEL_NAME,
    alias: str = DEFAULT_CHAMPION_ALIAS,
) -> dict[str, Any]:
    """Execute complete Stage 4 drift monitoring and v1 group-wise evaluation."""
    raw_train = pd.read_csv(train_path)
    raw_later = pd.read_csv(later_path)

    clean_train = clean_training_data(raw_train)
    clean_later = clean_training_data(raw_later)

    # 1. PSI Drift Monitoring
    psi_scores = compute_dataset_psi(clean_train, clean_later)
    most_drifted = identify_most_drifted_feature(psi_scores)

    # 2. Load v1 @champion from MLflow
    model, version, run_id = load_champion_model_from_mlflow(
        tracking_uri=tracking_uri,
        model_name=model_name,
        alias=alias,
    )

    # 3. Group-wise Evaluation on cleaned later.csv
    eval_results = evaluate_model_by_group(model, clean_later, group_col="city_zone")

    return {
        "psi_scores": psi_scores,
        "most_drifted_feature": most_drifted,
        "champion_version": version,
        "champion_run_id": run_id,
        "overall_mae": eval_results["overall_mae"],
        "mae_by_group": eval_results["group_maes"],
        "worst_served_group": eval_results["worst_served_group"],
    }


if __name__ == "__main__":
    report = run_monitoring_report()
    print("=" * 60)
    print("STAGE 4: PSI DRIFT MONITORING REPORT")
    print("=" * 60)
    for feat, score in report["psi_scores"].items():
        print(f"  {feat:18s}: {score:.6f}")
    print(f"Most Drifted Feature: {report['most_drifted_feature']}")

    print("\n" + "=" * 60)
    print("STAGE 4: V1 GROUP-WISE EVALUATION (MLFLOW @champion)")
    print("=" * 60)
    print(f"Champion Model Version: {report['champion_version']} (run_id: {report['champion_run_id']})")
    print(f"Overall MAE on later.csv: {report['overall_mae']:.4f}")
    for zone, mae in report["mae_by_group"].items():
        print(f"  Zone '{zone}': MAE = {mae:.4f}")
    print(f"Worst Served Group: {report['worst_served_group']}")
