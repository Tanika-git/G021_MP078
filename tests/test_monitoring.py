import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mp078.cleaning import NUMERIC_FEATURES
from mp078.monitoring import (
    calculate_feature_psi,
    compute_dataset_psi,
    evaluate_model_by_group,
    identify_most_drifted_feature,
    load_champion_model_from_mlflow,
)


def test_calculate_feature_psi_identical_distribution():
    rng = np.random.default_rng(42)
    expected = rng.normal(50.0, 10.0, size=1000)
    actual = rng.normal(50.0, 10.0, size=500)

    psi = calculate_feature_psi(expected, actual, num_bins=10, epsilon=1e-4)
    assert np.isfinite(psi)
    assert psi >= 0.0
    # Stable distribution should have PSI < 0.10
    assert psi < 0.10


def test_calculate_feature_psi_drifted_distribution():
    rng = np.random.default_rng(42)
    expected = rng.uniform(0.0, 10.0, size=1000)
    # Substantial drift: shifted to a different range
    actual = rng.uniform(8.0, 20.0, size=500)

    psi = calculate_feature_psi(expected, actual, num_bins=10, epsilon=1e-4)
    assert np.isfinite(psi)
    # Significant drift should exceed 0.25
    assert psi > 0.25


def test_psi_zero_frequency_epsilon_handling():
    # Dataset where some bins in actual will have zero observations
    expected = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] * 10)
    # actual only contains values in the lower half
    actual = np.array([1.0, 2.0, 3.0] * 20)

    # Must complete without division-by-zero or math errors
    psi = calculate_feature_psi(expected, actual, num_bins=10, epsilon=1e-4)
    assert np.isfinite(psi)
    assert not np.isnan(psi)


def test_compute_dataset_psi_keys_and_ranking():
    rng = np.random.default_rng(100)
    n = 200

    train_data = {
        col: rng.uniform(10.0, 50.0, size=n)
        for col in NUMERIC_FEATURES
    }
    later_data = {
        col: rng.uniform(10.0, 50.0, size=n)
        for col in NUMERIC_FEATURES
    }
    # Deliberately drift 'age_years'
    later_data["age_years"] = rng.uniform(60.0, 100.0, size=n)

    train_df = pd.DataFrame(train_data)
    later_df = pd.DataFrame(later_data)

    psi_scores = compute_dataset_psi(train_df, later_df, features=NUMERIC_FEATURES, num_bins=10)
    assert set(psi_scores.keys()) == set(NUMERIC_FEATURES)
    for col, val in psi_scores.items():
        assert np.isfinite(val)

    most_drifted = identify_most_drifted_feature(psi_scores)
    assert most_drifted == "age_years"


def test_evaluate_model_by_group():
    # Create dummy pipeline with numeric scaler and linear regressor
    from mp078.train import build_pipeline
    from sklearn.linear_model import Ridge

    model = build_pipeline(Ridge())

    # Train dummy model on minimal valid feature dataframe
    n = 60
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "age_years": rng.uniform(1.0, 10.0, size=n),
        "km_driven": rng.uniform(1000.0, 50000.0, size=n),
        "engine_cc": rng.choice([100, 150, 200], size=n),
        "owners": rng.choice([1, 2], size=n),
        "service_records": rng.choice([1, 5], size=n),
        "accidents": rng.choice([0, 1], size=n),
        "brand_tier": rng.choice(["budget", "mid"], size=n),
        "city_zone": ["North"] * 20 + ["South"] * 20 + ["Central"] * 20,
        "resale_thousand_rs": rng.uniform(30.0, 70.0, size=n),
    })
    from mp078.cleaning import clean_features
    X = clean_features(df)
    y = df["resale_thousand_rs"]
    model.fit(X, y)

    # Evaluate
    results = evaluate_model_by_group(model, df, group_col="city_zone", target_col="resale_thousand_rs")
    assert "overall_mae" in results
    assert "group_maes" in results
    assert "worst_served_group" in results
    assert set(results["group_maes"].keys()) == {"North", "South", "Central"}
    assert results["overall_mae"] >= 0.0
    assert results["worst_served_group"] in ["North", "South", "Central"]


def test_load_champion_model_from_mlflow(tmp_path):
    import mlflow
    from sklearn.dummy import DummyRegressor

    # Save existing MLflow configuration.
    old_tracking_uri = mlflow.get_tracking_uri()
    old_registry_uri = mlflow.get_registry_uri()

    # Create an isolated temporary MLflow database.
    tracking_uri = f"sqlite:///{(tmp_path / 'test_mlflow.db').as_posix()}"

    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        mlflow.set_experiment("test-monitoring")

        model_name = "test-bike-price-predictor"

        # Create and train a small test model.
        model = DummyRegressor(strategy="mean")
        model.fit([[1], [2], [3]], [10, 20, 30])

        # Log the model.
        with mlflow.start_run() as run:
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
            )
            run_id = run.info.run_id

        # Register the model.
        model_uri = f"runs:/{run_id}/model"
        registered = mlflow.register_model(
            model_uri=model_uri,
            name=model_name,
        )

        # Assign the champion alias.
        client = mlflow.tracking.MlflowClient(
            tracking_uri=tracking_uri,
            registry_uri=tracking_uri,
        )

        client.set_registered_model_alias(
            model_name,
            "champion",
            registered.version,
        )

        # Test the actual project loading function.
        loaded_model, version, loaded_run_id = (
            load_champion_model_from_mlflow(
                tracking_uri=tracking_uri,
                model_name=model_name,
                alias="champion",
            )
        )

        assert loaded_model is not None
        assert str(version) == str(registered.version)
        assert loaded_run_id == run_id

        predictions = loaded_model.predict([[4]])
        assert len(predictions) == 1

    finally:
        # Restore previous MLflow configuration.
        mlflow.set_tracking_uri(old_tracking_uri)
        mlflow.set_registry_uri(old_registry_uri)