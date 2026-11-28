from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


def configure_mlflow(tracking_uri: str, experiment_name: str) -> tuple[MlflowClient, str]:
    """Configure the MLflow tracking URI and ensure the target experiment exists."""
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)
    return client, experiment.experiment_id


def log_experiment_run(
    run_name: str,
    data_sha256: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    model: Any,
    input_example: pd.DataFrame | None = None,
) -> tuple[str, str]:
    """
    Log a single training experiment to MLflow.

    Always logs `data_sha256` from the original raw train.csv and logs the
    scikit-learn pipeline using cloudpickle serialization to avoid MLflow 3
    untrusted-types errors.
    """
    if not any("mae" in metric_name.lower() for metric_name in metrics):
        raise ValueError("At least one logged metric name must contain 'mae'.")

    sanitized_params = {
        key: str(value) if isinstance(value, (list, dict, tuple)) else value
        for key, value in params.items()
    }

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_params(sanitized_params)
        mlflow.log_metrics(metrics)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            serialization_format="cloudpickle",
            input_example=input_example,
        )
        return run.info.run_id, model_info.model_uri


def register_champion_model(
    tracking_uri: str,
    model_uri: str,
    registered_model_name: str,
    alias: str = "champion",
) -> str:
    """Register the selected model in MLflow Model Registry and assign its alias."""
    mlflow.set_tracking_uri(tracking_uri)
    registered_version = mlflow.register_model(
        model_uri=model_uri,
        name=registered_model_name,
    )
    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=alias,
        version=registered_version.version,
    )
    return str(registered_version.version)
