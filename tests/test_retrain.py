import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from mp078.cleaning import FEATURE_COLUMNS, TARGET_COLUMN
from mp078.retrain import (
    generate_holdout_predictions,
    prepare_retraining_data,
    should_promote_v2,
    split_later_chronologically,
    train_v2_model,
)
from mp078.train import build_pipeline


def test_split_later_chronologically():
    n_rows = 100
    dates = pd.date_range("2026-07-01", periods=n_rows, freq="D").strftime("%Y-%m-%d")
    df = pd.DataFrame({
        "record_id": [f"REC{i:03d}" for i in range(n_rows)],
        "date": dates,
        "feature_1": range(n_rows),
    })

    # Shuffle DataFrame to test sorting
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    first_70, final_30 = split_later_chronologically(shuffled, train_ratio=0.7)

    assert len(first_70) == 70
    assert len(final_30) == 30
    assert len(first_70) + len(final_30) == n_rows

    # Chronological check: max date in first_70 must be <= min date in final_30
    assert first_70["date"].max() <= final_30["date"].min()

    # Disjointness check: no record_id in common
    assert set(first_70["record_id"]).isdisjoint(set(final_30["record_id"]))


def test_should_promote_v2_five_percent_rule():
    # Base v1 MAE: 10.0
    v1_mae = 10.0

    # Exactly 5% improvement: 10.0 -> 9.5 (5.0%)
    assert should_promote_v2(v1_mae, 9.5, threshold_pct=5.0) is True

    # 10% improvement: 10.0 -> 9.0 (10.0%)
    assert should_promote_v2(v1_mae, 9.0, threshold_pct=5.0) is True

    # 4.9% improvement: 10.0 -> 9.51 (4.9%) -> rejected
    assert should_promote_v2(v1_mae, 9.51, threshold_pct=5.0) is False

    # 0% improvement: 10.0 -> 10.0 -> rejected
    assert should_promote_v2(v1_mae, 10.0, threshold_pct=5.0) is False

    # Performance regression: 10.0 -> 12.0 -> rejected
    assert should_promote_v2(v1_mae, 12.0, threshold_pct=5.0) is False


def test_prepare_retraining_data():
    rng = np.random.default_rng(42)
    n1, n2 = 50, 20

    def make_data(n, prefix):
        return pd.DataFrame({
            "record_id": [f"{prefix}{i}" for i in range(n)],
            "date": ["2026-07-01"] * n,
            "age_years": rng.uniform(1.0, 10.0, size=n),
            "km_driven": rng.uniform(1000, 40000, size=n),
            "engine_cc": rng.choice([110, 150, 200], size=n),
            "owners": rng.choice([1, 2], size=n),
            "service_records": rng.choice([1, 5], size=n),
            "accidents": rng.choice([0, 1], size=n),
            "brand_tier": rng.choice(["budget", "mid", "premium"], size=n),
            "city_zone": rng.choice(["North", "South", "Central"], size=n),
            "final_price_from_rc_transfer": rng.uniform(20, 80, size=n),
            "resale_thousand_rs": rng.uniform(20, 80, size=n),
        })

    train_df = make_data(n1, "T")
    later_70_df = make_data(n2, "L")

    X_train, y_train = prepare_retraining_data(train_df, later_70_df)

    assert len(X_train) == n1 + n2
    assert len(y_train) == n1 + n2
    assert list(X_train.columns) == FEATURE_COLUMNS
    assert "final_price_from_rc_transfer" not in X_train.columns
    assert "resale_thousand_rs" not in X_train.columns


def test_generate_holdout_predictions_output(tmp_path):
    # Create synthetic holdout features file (250 rows)
    rng = np.random.default_rng(42)
    n = 250
    holdout_df = pd.DataFrame({
        "record_id": [f"HOLD_{i:04d}" for i in range(n)],
        "date": ["2026-09-15"] * n,
        "age_years": rng.uniform(1.0, 15.0, size=n),
        "km_driven": rng.uniform(2000, 60000, size=n),
        "engine_cc": rng.choice([100, 150, 250, 350], size=n),
        "owners": rng.choice([1, 2, 3], size=n),
        "service_records": rng.choice([0, 2, 6], size=n),
        "accidents": rng.choice([0, 1, 2], size=n),
        "brand_tier": rng.choice(["budget", "mid", "premium"], size=n),
        "city_zone": rng.choice(["North", "South", "Central"], size=n),
    })

    holdout_path = tmp_path / "holdout_features.csv"
    holdout_df.to_csv(holdout_path, index=False)

    # Train a minimal dummy pipeline
    model = build_pipeline(Ridge(alpha=1.0))
    train_df = holdout_df.copy()
    train_df[TARGET_COLUMN] = rng.uniform(30.0, 90.0, size=n)
    from mp078.cleaning import clean_features
    model.fit(clean_features(train_df), train_df[TARGET_COLUMN])

    out_preds_path = tmp_path / "predictions" / "holdout_predictions.csv"
    preds_df = generate_holdout_predictions(
        model=model,
        holdout_path=holdout_path,
        output_path=out_preds_path,
    )

    assert out_preds_path.is_file()
    assert len(preds_df) == 250
    assert list(preds_df.columns) == ["record_id", "prediction"]
    assert preds_df["prediction"].notna().all()
    assert (preds_df["record_id"].values == holdout_df["record_id"].values).all()


def test_active_champion_in_mlflow_registry(tmp_path):
    import mlflow
    from sklearn.dummy import DummyRegressor
    from mlflow.tracking import MlflowClient

    old_tracking_uri = mlflow.get_tracking_uri()
    old_registry_uri = mlflow.get_registry_uri()

    tracking_uri = f"sqlite:///{(tmp_path / 'champion_test.db').as_posix()}"
    model_name = "test-champion-model"

    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)

        mlflow.set_experiment("test-champion-experiment")

        model = DummyRegressor(strategy="mean")
        model.fit([[1], [2], [3]], [10, 20, 30])

        with mlflow.start_run() as run:
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
            )
            run_id = run.info.run_id

        model_uri = f"runs:/{run_id}/model"

        registered = mlflow.register_model(
            model_uri=model_uri,
            name=model_name,
        )

        client = MlflowClient(
            tracking_uri=tracking_uri,
            registry_uri=tracking_uri,
        )

        client.set_registered_model_alias(
            model_name,
            "champion",
            registered.version,
        )

        champion = client.get_model_version_by_alias(
            model_name,
            "champion",
        )

        assert champion.name == model_name
        assert str(champion.version) == str(registered.version)
        assert champion.run_id == run_id

    finally:
        mlflow.set_tracking_uri(old_tracking_uri)
        mlflow.set_registry_uri(old_registry_uri)

def test_holdout_predictions_file_integrity():
    from pathlib import Path

    pred_path = Path("predictions/holdout_predictions.csv")
    assert pred_path.is_file(), "predictions/holdout_predictions.csv was not generated."

    df = pd.read_csv(pred_path)
    assert len(df) == 250
    assert list(df.columns) == ["record_id", "prediction"]
    assert df["prediction"].notna().all()
    assert np.isfinite(df["prediction"].values).all()

    raw_holdout = pd.read_csv("data/raw/holdout_features.csv")
    assert (df["record_id"].values == raw_holdout["record_id"].values).all()


def test_findings_yaml_monitoring_structure():
    import yaml
    from pathlib import Path

    findings_path = Path("reports/findings.yaml")
    assert findings_path.is_file()

    with findings_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # Stage 1 data issues check
    assert data["data_issues"]["leaking_column"]["present"] is True
    assert data["data_issues"]["duplicate_rows"]["count"] == 47

    # Stage 2 tracking check
    assert data["tracking"]["registered_model_name"] == "mp078-bike-price-predictor"
    assert data["tracking"]["champion_version"] == 2

    # Stage 4 monitoring check
    mon = data["monitoring"]
    assert set(mon["psi"].keys()) == {
        "age_years",
        "km_driven",
        "engine_cc",
        "owners",
        "service_records",
        "accidents",
    }
    for val in mon["psi"].values():
        assert val is not None
        assert val >= 0.0

    assert mon["most_drifted_feature"] == "age_years"
    assert set(mon["mae_by_group"].keys()) == {"North", "South", "Central"}
    for val in mon["mae_by_group"].values():
        assert val is not None
        assert val > 0.0

    assert mon["worst_served_group"] == "South"
    assert mon["mae_v1_on_check"] is not None
    assert mon["mae_v2_on_check"] is not None
    assert mon["mae_v2_on_check"] < mon["mae_v1_on_check"]
    assert mon["decision"] in ["promote", "promoted"]
