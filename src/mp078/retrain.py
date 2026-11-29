import re
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from mp078.cleaning import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    clean_features,
    clean_training_data,
    compute_file_sha256,
    split_features_and_target,
)
from mp078.mlflow_tracking import (
    DEFAULT_TRACKING_URI,
    configure_mlflow,
    log_experiment_run,
)
from mp078.monitoring import (
    DEFAULT_CHAMPION_ALIAS,
    DEFAULT_MODEL_NAME,
    compute_dataset_psi,
    evaluate_model_by_group,
    identify_most_drifted_feature,
    load_champion_model_from_mlflow,
)
from mp078.train import build_pipeline, get_model_configs, load_params, save_model


def split_later_chronologically(
    later_df: pd.DataFrame,
    train_ratio: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sort later.csv chronologically by date and split into the first 70% (210 records)
    and the final 30% (90 records).

    Uses a stable sort (mergesort) to preserve record ordering within the same date.
    Strictly guarantees that no record in the final 30% is present in the first 70%.
    """
    if "date" not in later_df.columns:
        raise ValueError("DataFrame must contain a 'date' column for chronological splitting.")

    sorted_df = later_df.sort_values(by="date", kind="mergesort").reset_index(drop=True)
    n_train = int(len(sorted_df) * train_ratio)

    first_70 = sorted_df.iloc[:n_train].copy().reset_index(drop=True)
    final_30 = sorted_df.iloc[n_train:].copy().reset_index(drop=True)

    if "record_id" in sorted_df.columns:
        overlap = set(first_70["record_id"]).intersection(set(final_30["record_id"]))
        if overlap:
            raise ValueError(f"Data leakage detected: {len(overlap)} records overlap between splits.")

    return first_70, final_30


def prepare_retraining_data(
    clean_train_df: pd.DataFrame,
    later_70_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Combine 100% of cleaned train.csv with the first 70% of cleaned later.csv.
    Extract the eight valid model features and the target.
    """
    combined_df = pd.concat([clean_train_df, later_70_df], ignore_index=True)
    return split_features_and_target(combined_df)


def train_v2_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> Pipeline:
    """
    Train v2 using the exact Ridge(alpha=1.0) architecture to maintain full
    pipeline parity with the Stage 2 champion v1 model.
    """
    configs = get_model_configs(random_state=random_state)
    ridge_cfg = [cfg for cfg in configs if cfg["name"] == "ridge_regression"]
    if not ridge_cfg:
        raise ValueError("ridge_regression configuration not found in model configs.")

    pipeline = build_pipeline(ridge_cfg[0]["estimator"])
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_v1_and_v2_on_check(
    v1_model: Any,
    v2_model: Any,
    check_df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> dict[str, float]:
    """
    Evaluate both v1 and v2 on the exact same final 90 records of later.csv.
    Computes both MAE values, the absolute reduction, and percentage improvement.
    """
    if target_col not in check_df.columns:
        raise ValueError(f"Target column '{target_col}' missing from check DataFrame.")

    X_check = clean_features(check_df)
    y_check = pd.to_numeric(check_df[target_col], errors="coerce")

    v1_preds = v1_model.predict(X_check)
    v2_preds = v2_model.predict(X_check)

    mae_v1 = float(mean_absolute_error(y_check, v1_preds))
    mae_v2 = float(mean_absolute_error(y_check, v2_preds))

    mae_diff = mae_v1 - mae_v2
    improvement_pct = (mae_diff / mae_v1) * 100.0 if mae_v1 > 0 else 0.0

    return {
        "mae_v1_on_check": mae_v1,
        "mae_v2_on_check": mae_v2,
        "mae_reduction": mae_diff,
        "improvement_pct": improvement_pct,
    }


def should_promote_v2(v1_mae: float, v2_mae: float, threshold_pct: float = 5.0) -> bool:
    """
    Client's promotion rule: promote v2 only if its MAE on the final 30% check set
    is at least 5% lower than v1's MAE on the same records.
    """
    if v1_mae <= 0:
        return False
    improvement_pct = ((v1_mae - v2_mae) / v1_mae) * 100.0
    return improvement_pct >= threshold_pct


def log_and_register_v2(
    tracking_uri: str,
    experiment_name: str,
    registered_model_name: str,
    model: Pipeline,
    data_sha256: str,
    metrics: dict[str, float],
    params: dict[str, Any],
    input_example: pd.DataFrame,
) -> tuple[str, str, str]:
    """
    Log the v2 training run and register version 2 under the existing registered model.
    """
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)

    run_id, model_uri = log_experiment_run(
        run_name="retrain_v2_ridge",
        data_sha256=data_sha256,
        params=params,
        metrics=metrics,
        model=model,
        input_example=input_example,
    )

    mlflow.set_tracking_uri(tracking_uri)
    reg_model = mlflow.register_model(
        model_uri=model_uri,
        name=registered_model_name,
    )
    return run_id, model_uri, str(reg_model.version)


def promote_champion_alias(
    tracking_uri: str,
    registered_model_name: str,
    version: str,
    alias: str = "champion",
    model: Pipeline | None = None,
    model_output_path: str | Path = "models/model.joblib",
) -> None:
    """
    Update the MLflow @champion alias to point to the newly promoted version,
    and persist the artifact to models/model.joblib.
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=alias,
        version=version,
    )

    if model is not None:
        save_model(model, output_path=model_output_path)


def generate_holdout_predictions(
    model: Any,
    holdout_path: str | Path = "data/raw/holdout_features.csv",
    output_path: str | Path = "predictions/holdout_predictions.csv",
) -> pd.DataFrame:
    """
    Load holdout_features.csv, clean and select the eight model features,
    generate predictions using the provided champion model, and save to CSV.

    Ensures exactly 250 predictions, no missing values, and columns: record_id,prediction.
    """
    path = Path(holdout_path)
    if not path.is_file():
        raise FileNotFoundError(f"Holdout features file not found: {path}")

    holdout_df = pd.read_csv(path)
    if "record_id" not in holdout_df.columns:
        raise ValueError("Holdout dataset must contain a 'record_id' column.")

    X_holdout = clean_features(holdout_df)
    preds = model.predict(X_holdout)

    results_df = pd.DataFrame({
        "record_id": holdout_df["record_id"],
        "prediction": preds,
    })

    if len(results_df) != 250:
        raise ValueError(f"Expected exactly 250 predictions, got {len(results_df)}.")
    if results_df["prediction"].isna().any():
        raise ValueError("Predictions contain null or missing values.")
    if list(results_df.columns) != ["record_id", "prediction"]:
        raise ValueError(f"Invalid columns in holdout predictions: {results_df.columns.tolist()}")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_file, index=False)

    return results_df


def update_findings_yaml(
    findings_path: str | Path = "reports/findings.yaml",
    psi_scores: dict[str, float] | None = None,
    most_drifted_feature: str | None = None,
    mae_by_group: dict[str, float] | None = None,
    worst_served_group: str | None = None,
    mae_v1_on_check: float | None = None,
    mae_v2_on_check: float | None = None,
    decision: str = "promote",
    champion_version: int = 2,
) -> None:
    """
    Safely update the monitoring block and champion_version in reports/findings.yaml,
    preserving all existing Stage 1-3 findings, comments, and structure.
    """
    path = Path(findings_path)
    if not path.is_file():
        raise FileNotFoundError(f"Findings file not found: {path}")

    content = path.read_text(encoding="utf-8")

    # Update champion_version if promoted
    content = re.sub(
        r"champion_version:\s*\d+",
        f"champion_version: {champion_version}",
        content,
    )

    # Update PSI section
    if psi_scores:
        for feat, score in psi_scores.items():
            content = re.sub(
                rf"(^\s*{feat}:\s*).*$",
                rf"\g<1>{score:.4f}",
                content,
                flags=re.MULTILINE,
            )

    # Update most_drifted_feature
    if most_drifted_feature:
        content = re.sub(
            r"most_drifted_feature:\s*.*",
            f"most_drifted_feature: {most_drifted_feature}",
            content,
        )

    # Update mae_by_group
    if mae_by_group:
        for zone, mae in mae_by_group.items():
            content = re.sub(
                rf"(^\s*['\"]?{zone}['\"]?:\s*).*$",
                rf"\g<1>{mae:.4f}",
                content,
                flags=re.MULTILINE,
            )

    # Update worst_served_group
    if worst_served_group:
        content = re.sub(
            r"worst_served_group:\s*.*",
            f"worst_served_group: {worst_served_group}",
            content,
        )

    # Update mae_v1_on_check
    if mae_v1_on_check is not None:
        content = re.sub(
            r"(mae_v1_on_check:\s*)[^\s#]+(\s*#.*)?",
            rf"\g<1>{mae_v1_on_check:.4f}\g<2>",
            content,
        )

    # Update mae_v2_on_check
    if mae_v2_on_check is not None:
        content = re.sub(
            r"(mae_v2_on_check:\s*)[^\s#]+(\s*#.*)?",
            rf"\g<1>{mae_v2_on_check:.4f}\g<2>",
            content,
        )

    # Update decision
    content = re.sub(
        r"(decision:\s*)[^\s#]+(\s*#.*)?",
        rf"\g<1>{decision}\g<2>",
        content,
    )

    path.write_text(content, encoding="utf-8")


def run_stage4_pipeline(
    params_path: str | Path = "params.yaml",
) -> dict[str, Any]:
    """
    Execute full Stage 4 workflow:
    1. Load datasets and params.
    2. Compute PSI on train vs later (10 bins) and identify most drifted feature.
    3. Load v1 from MLflow @champion and evaluate group-wise on later.csv.
    4. Chronologically split later.csv (70% train, 30% check).
    5. Train v2 Ridge on train + first 70% of later.
    6. Evaluate v1 and v2 on the final 30% check set.
    7. Log v2 to MLflow and register as version 2.
    8. Apply the 5% promotion rule: update @champion alias if promoted.
    9. Load champion from MLflow and generate holdout predictions (250 records).
    10. Update reports/findings.yaml with measured outputs.
    """
    params = load_params(params_path)
    data_cfg = params["data"]
    mlflow_cfg = params["mlflow"]
    train_cfg = params.get("training", {})

    raw_train_path = Path(data_cfg["raw_train_path"])
    raw_later_path = Path(data_cfg["raw_later_path"])
    raw_holdout_path = Path(data_cfg["raw_holdout_path"])

    data_sha256 = compute_file_sha256(raw_train_path)

    # 1. Load and clean
    raw_train = pd.read_csv(raw_train_path)
    raw_later = pd.read_csv(raw_later_path)

    clean_train = clean_training_data(raw_train)
    clean_later = clean_training_data(raw_later)

    # 2. PSI Drift Monitoring
    psi_scores = compute_dataset_psi(clean_train, clean_later)
    most_drifted = identify_most_drifted_feature(psi_scores)

    # 3. Load v1 from MLflow @champion
    tracking_uri = mlflow_cfg["tracking_uri"]
    reg_model_name = mlflow_cfg["registered_model_name"]
    champion_alias = mlflow_cfg.get("champion_alias", "champion")
    exp_name = mlflow_cfg["experiment_name"]

    v1_model, v1_version, v1_run_id = load_champion_model_from_mlflow(
        tracking_uri=tracking_uri,
        model_name=reg_model_name,
        alias=champion_alias,
    )

    v1_group_eval = evaluate_model_by_group(v1_model, clean_later, group_col="city_zone")

    # 4. Chronological 70/30 split on later.csv
    later_70, later_30 = split_later_chronologically(clean_later, train_ratio=0.7)

    # 5. Retrain v2 (Ridge) on clean_train + later_70
    X_v2_train, y_v2_train = prepare_retraining_data(clean_train, later_70)
    v2_model = train_v2_model(X_v2_train, y_v2_train, random_state=int(train_cfg.get("random_state", 42)))

    # 6. Evaluate v1 vs v2 on the final 30% check set
    comparison = evaluate_v1_and_v2_on_check(v1_model, v2_model, later_30)
    mae_v1_check = comparison["mae_v1_on_check"]
    mae_v2_check = comparison["mae_v2_on_check"]
    promoted = should_promote_v2(mae_v1_check, mae_v2_check, threshold_pct=5.0)
    decision = "promote" if promoted else "keep"

    # 7. Log v2 to MLflow and register
    v2_params = {
        "model_family": "Ridge",
        "alpha": 1.0,
        "retrain_train_rows": len(X_v2_train),
        "clean_train_rows": len(clean_train),
        "later_70_rows": len(later_70),
        "check_30_rows": len(later_30),
        "v1_run_id": v1_run_id,
        "v1_version": v1_version,
        "promoted": promoted,
    }
    v2_metrics = {
        "mae_v1_on_check": mae_v1_check,
        "mae_v2_on_check": mae_v2_check,
        "mae_reduction": comparison["mae_reduction"],
        "improvement_pct": comparison["improvement_pct"],
        "train_mae": float(mean_absolute_error(y_v2_train, v2_model.predict(X_v2_train))),
    }

    v2_run_id, v2_model_uri, v2_version = log_and_register_v2(
        tracking_uri=tracking_uri,
        experiment_name=exp_name,
        registered_model_name=reg_model_name,
        model=v2_model,
        data_sha256=data_sha256,
        metrics=v2_metrics,
        params=v2_params,
        input_example=X_v2_train.iloc[:5],
    )

    # 8. Update @champion alias if promoted
    final_champion_version = v1_version
    if promoted:
        promote_champion_alias(
            tracking_uri=tracking_uri,
            registered_model_name=reg_model_name,
            version=v2_version,
            alias=champion_alias,
            model=v2_model,
            model_output_path=train_cfg.get("model_output_path", "models/model.joblib"),
        )
        final_champion_version = v2_version

    # 9. Load champion model through @champion alias from MLflow again
    active_champion, active_version, _ = load_champion_model_from_mlflow(
        tracking_uri=tracking_uri,
        model_name=reg_model_name,
        alias=champion_alias,
    )

    # Generate holdout predictions
    holdout_preds_df = generate_holdout_predictions(
        model=active_champion,
        holdout_path=raw_holdout_path,
        output_path="predictions/holdout_predictions.csv",
    )

    # 10. Update findings.yaml
    update_findings_yaml(
        findings_path="reports/findings.yaml",
        psi_scores=psi_scores,
        most_drifted_feature=most_drifted,
        mae_by_group=v1_group_eval["group_maes"],
        worst_served_group=v1_group_eval["worst_served_group"],
        mae_v1_on_check=mae_v1_check,
        mae_v2_on_check=mae_v2_check,
        decision=decision,
        champion_version=int(final_champion_version),
    )

    return {
        "psi_scores": psi_scores,
        "most_drifted_feature": most_drifted,
        "v1_overall_mae": v1_group_eval["overall_mae"],
        "v1_group_maes": v1_group_eval["group_maes"],
        "worst_served_group": v1_group_eval["worst_served_group"],
        "v1_version": v1_version,
        "v2_version": v2_version,
        "v2_run_id": v2_run_id,
        "mae_v1_on_check": mae_v1_check,
        "mae_v2_on_check": mae_v2_check,
        "improvement_pct": comparison["improvement_pct"],
        "promoted": promoted,
        "decision": decision,
        "final_champion_version": final_champion_version,
        "holdout_count": len(holdout_preds_df),
    }


if __name__ == "__main__":
    summary = run_stage4_pipeline()
    print("=" * 60)
    print("STAGE 4 PIPELINE EXECUTION SUMMARY")
    print("=" * 60)
    print(f"Most Drifted Feature:     {summary['most_drifted_feature']}")
    print(f"Worst Served Group (v1):   {summary['worst_served_group']}")
    print(f"v1 MAE on last 30% check:  {summary['mae_v1_on_check']:.4f}")
    print(f"v2 MAE on last 30% check:  {summary['mae_v2_on_check']:.4f}")
    print(f"Improvement:              {summary['improvement_pct']:.2f}% (Promotion threshold: >= 5.0%)")
    print(f"Promotion Decision:       {summary['decision'].upper()}")
    print(f"v2 Registered Version:    {summary['v2_version']} (Run ID: {summary['v2_run_id']})")
    print(f"Active MLflow @champion:  version {summary['final_champion_version']}")
    print(f"Holdout Predictions:      {summary['holdout_count']} rows saved to predictions/holdout_predictions.csv")
