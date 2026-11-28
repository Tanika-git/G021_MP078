import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from mp078.cleaning import FEATURE_COLUMNS, split_features_and_target
from mp078.train import (
    build_pipeline,
    build_preprocessor,
    evaluate_candidate,
    get_model_configs,
    load_saved_model,
    save_model,
)


def _synthetic_cleaned_df(n_rows: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.uniform(0.5, 14.0, size=n_rows)
    km = rng.uniform(2000.0, 85000.0, size=n_rows)
    cc = rng.choice([110, 125, 150, 200, 350], size=n_rows)
    owners = rng.integers(1, 4, size=n_rows)
    services = rng.integers(0, 15, size=n_rows)
    accidents = rng.integers(0, 3, size=n_rows)
    brand_tier = rng.choice(["budget", "mid", "premium"], size=n_rows)
    city_zone = rng.choice(["North", "South", "Central"], size=n_rows)

    tier_bonus = pd.Series(brand_tier).map({"budget": 0.0, "mid": 18.0, "premium": 45.0}).to_numpy()
    target = (
        65.0
        + 0.18 * cc
        - 3.5 * age
        - 0.00025 * km
        - 4.0 * owners
        + 0.6 * services
        - 5.0 * accidents
        + tier_bonus
        + rng.normal(0.0, 2.0, size=n_rows)
    )

    return pd.DataFrame(
        {
            "age_years": age,
            "km_driven": km,
            "engine_cc": cc,
            "owners": owners,
            "service_records": services,
            "accidents": accidents,
            "brand_tier": brand_tier,
            "city_zone": city_zone,
            "resale_thousand_rs": target,
        }
    )


def test_preprocessor_handles_missing_and_unseen_categories():
    df = _synthetic_cleaned_df(n_rows=30)
    X, _ = split_features_and_target(df)

    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X.iloc[:20])

    X_test = X.iloc[20:].copy()
    X_test.iloc[0, X_test.columns.get_loc("km_driven")] = np.nan
    X_test.iloc[1, X_test.columns.get_loc("brand_tier")] = "luxury_unknown"
    X_test_transformed = preprocessor.transform(X_test)

    assert X_train_transformed.shape[0] == 20
    assert X_test_transformed.shape[0] == 10
    assert np.isfinite(X_test_transformed).all()


def test_at_least_three_model_configs_train_and_beat_baseline():
    df = _synthetic_cleaned_df(n_rows=80)
    X, y = split_features_and_target(df)

    X_train, X_val = X.iloc[:60], X.iloc[60:]
    y_train, y_val = y.iloc[:60], y.iloc[60:]

    configs = get_model_configs(random_state=42)
    assert len(configs) >= 3

    baseline_mae = float(np.mean(np.abs(y_val - y_train.mean())))

    for cfg in configs:
        metrics = evaluate_candidate(
            estimator=cfg["estimator"],
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            cv_folds=3,
        )
        assert set(["val_mae", "cv_mae", "train_mae", "val_rmse", "val_r2"]).issubset(metrics)
        assert metrics["val_mae"] >= 0.0
        assert metrics["val_mae"] < baseline_mae


def test_save_and_load_model_predictions_match(tmp_path):
    df = _synthetic_cleaned_df(n_rows=40)
    X, y = split_features_and_target(df)

    pipeline = build_pipeline(Ridge(alpha=1.0))
    pipeline.fit(X, y)

    artifact_path = save_model(pipeline, tmp_path / "model.joblib")
    loaded = load_saved_model(artifact_path)

    preds_original = pipeline.predict(X[FEATURE_COLUMNS])
    preds_loaded = loaded.predict(X[FEATURE_COLUMNS])

    assert preds_loaded.shape == (40,)
    assert np.issubdtype(preds_loaded.dtype, np.number)
    assert np.allclose(preds_original, preds_loaded)
