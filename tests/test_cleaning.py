import numpy as np
import pandas as pd
import pytest

from mp078.cleaning import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    clean_features,
    clean_training_data,
    split_features_and_target,
)


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "record_id": "R001",
                "date": "2026-01-10",
                "age_years": 4.0,
                "km_driven": 24.5,
                "engine_cc": 150,
                "owners": 1,
                "service_records": 6,
                "accidents": 0,
                "brand_tier": "mid",
                "city_zone": "Central",
                "final_price_from_rc_transfer": 82.0,
                "resale_thousand_rs": 82.1,
            },
            {
                # Exact duplicate of R001
                "record_id": "R001",
                "date": "2026-01-10",
                "age_years": 4.0,
                "km_driven": 24.5,
                "engine_cc": 150,
                "owners": 1,
                "service_records": 6,
                "accidents": 0,
                "brand_tier": "mid",
                "city_zone": "Central",
                "final_price_from_rc_transfer": 82.0,
                "resale_thousand_rs": 82.1,
            },
            {
                "record_id": "R002",
                "date": "2026-01-15",
                "age_years": 6.0,
                "km_driven": 41200.0,
                "engine_cc": 125,
                "owners": 2,
                "service_records": 8,
                "accidents": 1,
                "brand_tier": "budget",
                "city_zone": "North",
                "final_price_from_rc_transfer": 54.0,
                "resale_thousand_rs": 54.3,
            },
        ]
    )


def test_clean_training_data_dedup_unit_fix_and_leakage_drop():
    raw = _sample_raw_df()
    raw_snapshot = raw.copy(deep=True)

    cleaned = clean_training_data(raw)

    # Original DataFrame must remain untouched
    assert raw.equals(raw_snapshot)
    assert len(cleaned) == 2
    assert cleaned.duplicated().sum() == 0
    assert "final_price_from_rc_transfer" not in cleaned.columns
    assert TARGET_COLUMN in cleaned.columns

    central_km = cleaned.loc[cleaned["city_zone"] == "Central", "km_driven"].iloc[0]
    north_km = cleaned.loc[cleaned["city_zone"] == "North", "km_driven"].iloc[0]
    assert central_km == pytest.approx(24500.0)
    assert north_km == pytest.approx(41200.0)

    # Cleaning must be idempotent
    assert clean_training_data(cleaned).equals(cleaned)


def test_clean_training_data_handles_sentinels_and_categorical_variants():
    raw = pd.DataFrame(
        [
            {
                "record_id": "R010",
                "date": "2026-02-01",
                "age_years": -1,
                "km_driven": 18000.0,
                "engine_cc": 9999,
                "owners": 2,
                "service_records": -999,
                "accidents": 999,
                "brand_tier": "  BUDGET ",
                "city_zone": " north ",
                "final_price_from_rc_transfer": 45.0,
                "resale_thousand_rs": 45.5,
            },
            {
                "record_id": "R011",
                "date": "2026-02-02",
                "age_years": 3.0,
                "km_driven": 15000.0,
                "engine_cc": 160,
                "owners": 1,
                "service_records": 4,
                "accidents": 0,
                "brand_tier": "Premium",
                "city_zone": "SOUTH",
                "final_price_from_rc_transfer": 98.0,
                "resale_thousand_rs": np.nan,
            },
        ]
    )

    cleaned = clean_training_data(raw)

    # Row with missing target is dropped
    assert len(cleaned) == 1
    row = cleaned.iloc[0]
    assert pd.isna(row["age_years"])
    assert pd.isna(row["engine_cc"])
    assert pd.isna(row["service_records"])
    assert pd.isna(row["accidents"])
    assert row["brand_tier"] == "budget"
    assert row["city_zone"] == "North"


def test_clean_features_selects_exact_eight_columns_and_validates():
    cleaned = clean_training_data(_sample_raw_df())
    features = clean_features(cleaned)

    assert list(features.columns) == FEATURE_COLUMNS
    assert len(features) == 2

    with pytest.raises(ValueError, match="Missing features"):
        clean_features(cleaned.drop(columns=["engine_cc"]))


def test_split_features_and_target_returns_valid_xy():
    cleaned = clean_training_data(_sample_raw_df())
    X, y = split_features_and_target(cleaned)

    assert list(X.columns) == FEATURE_COLUMNS
    assert y.name == TARGET_COLUMN
    assert len(X) == len(y) == 2

    with pytest.raises(ValueError, match="Missing target column"):
        split_features_and_target(cleaned.drop(columns=[TARGET_COLUMN]))
