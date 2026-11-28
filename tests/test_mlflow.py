import hashlib
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient

from mp078.cleaning import FEATURE_COLUMNS
from mp078.train import load_saved_model, run_training


def _write_synthetic_raw_train_csv(path) -> str:
    rng = np.random.default_rng(123)
    n_rows = 60
    age = rng.uniform(1.0, 12.0, size=n_rows)
    km = rng.uniform(3000.0, 75000.0, size=n_rows)
    cc = rng.choice([110, 125, 150, 200, 350], size=n_rows)
    owners = rng.integers(1, 4, size=n_rows)
    services = rng.integers(1, 12, size=n_rows)
    accidents = rng.integers(0, 3, size=n_rows)
    brand_tier = rng.choice(["budget", "mid", "premium"], size=n_rows)
    city_zone = rng.choice(["North", "South", "Central"], size=n_rows)

    # Apply the Central unit mix-up in raw data to verify cleaning runs before training
    raw_km = np.where(city_zone == "Central", np.round(km / 1000.0, 2), np.round(km, 0))
    target = np.round(
        50.0 + 0.2 * cc - 2.8 * age - 0.0002 * km + rng.normal(0.0, 1.5, size=n_rows),
        1,
    )

    df = pd.DataFrame(
        {
            "record_id": [f"REC{i:03d}" for i in range(n_rows)],
            "date": pd.date_range("2026-01-01", periods=n_rows, freq="D").strftime("%Y-%m-%d"),
            "age_years": np.round(age, 1),
            "km_driven": raw_km,
            "engine_cc": cc,
            "owners": owners,
            "service_records": services,
            "accidents": accidents,
            "brand_tier": brand_tier,
            "city_zone": city_zone,
            "final_price_from_rc_transfer": target,
            "resale_thousand_rs": target,
        }
    )
    # Append 3 duplicate rows
    df_with_dups = pd.concat([df, df.iloc[:3]], ignore_index=True)
    df_with_dups.to_csv(path, index=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_mlflow_tracking_and_champion_registration(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    raw_train_path = tmp_path / "train.csv"
    expected_sha256 = _write_synthetic_raw_train_csv(raw_train_path)

    db_path = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    model_output_path = tmp_path / "models" / "model.joblib"
    params_path = tmp_path / "params.yaml"

    params = {
        "data": {
            "raw_train_path": str(raw_train_path),
        },
        "training": {
            "test_size": 0.2,
            "random_state": 42,
            "cv_folds": 3,
            "model_output_path": str(model_output_path),
        },
        "mlflow": {
            "tracking_uri": tracking_uri,
            "experiment_name": "test-mp078-exp",
            "registered_model_name": "test-mp078-model",
            "champion_alias": "champion",
        },
    }
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")

    # Ensure artifact store lands inside tmp_path rather than repo root
    monkeypatch.chdir(tmp_path)

    summary = run_training(params_path=params_path)

    assert db_path.is_file()
    assert summary["data_sha256"] == expected_sha256
    assert summary["registered_version"] == "1"
    assert summary["champion_alias"] == "champion"
    assert len(summary["results"]) >= 3

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name("test-mp078-exp")
    assert experiment is not None

    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) >= 3
    for run in runs:
        assert run.data.params.get("data_sha256") == expected_sha256
        assert any("mae" in k.lower() for k in run.data.metrics)

    champion_mv = client.get_model_version_by_alias("test-mp078-model", "champion")
    assert str(champion_mv.version) == "1"
    assert champion_mv.run_id == summary["best_run"]["run_id"]

    # Verify both MLflow @champion and saved joblib artifact load and predict identically
    mlflow_model = mlflow.sklearn.load_model("models:/test-mp078-model@champion")
    joblib_model = load_saved_model(model_output_path)

    sample_input = pd.DataFrame(
        [
            {
                "age_years": 3.5,
                "km_driven": 22000.0,
                "engine_cc": 150,
                "owners": 1,
                "service_records": 5,
                "accidents": 0,
                "brand_tier": "mid",
                "city_zone": "Central",
            }
        ]
    )[FEATURE_COLUMNS]

    mlflow_pred = mlflow_model.predict(sample_input)
    joblib_pred = joblib_model.predict(sample_input)
    assert np.allclose(mlflow_pred, joblib_pred)
    assert np.isfinite(joblib_pred[0])
