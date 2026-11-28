import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# The exact eight prediction-time inputs required by the client
FEATURE_COLUMNS = [
    "age_years",
    "km_driven",
    "engine_cc",
    "owners",
    "service_records",
    "accidents",
    "brand_tier",
    "city_zone",
]

NUMERIC_FEATURES = [
    "age_years",
    "km_driven",
    "engine_cc",
    "owners",
    "service_records",
    "accidents",
]

CATEGORICAL_FEATURES = [
    "brand_tier",
    "city_zone",
]

TARGET_COLUMN = "resale_thousand_rs"
LEAKAGE_COLUMNS = ["final_price_from_rc_transfer"]

_BRAND_TIER_CANONICAL = {
    "budget": "budget",
    "mid": "mid",
    "premium": "premium",
}

_CITY_ZONE_CANONICAL = {
    "north": "North",
    "south": "South",
    "central": "Central",
}

_COMMON_SENTINELS = (-999, -1)
_UPPER_SENTINELS = {
    "age_years": (999, 9999),
    "engine_cc": (9999,),
    "owners": (999, 9999),
    "service_records": (999, 9999),
    "accidents": (999, 9999),
}


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file without altering it."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Required data file not found: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and canonicalize known category spellings."""
    mappings = {
        "brand_tier": _BRAND_TIER_CANONICAL,
        "city_zone": _CITY_ZONE_CANONICAL,
    }
    for col, canonical_map in mappings.items():
        if col not in df.columns:
            continue
        series = df[col].astype("string").str.strip()
        lowered = series.str.lower()
        normalized = lowered.map(canonical_map)
        # Keep unrecognized non-null strings trimmed rather than silently dropping them
        df[col] = normalized.where(normalized.notna(), series)
        df[col] = df[col].replace("", pd.NA).astype("object")
        df.loc[df[col].isna(), col] = np.nan
    return df


def _replace_sentinels(df: pd.DataFrame) -> pd.DataFrame:
    """Convert numeric feature columns and replace impossible sentinel codes with NaN."""
    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            continue
        numeric_col = pd.to_numeric(df[col], errors="coerce")
        invalid_mask = numeric_col.isin(_COMMON_SENTINELS) | (numeric_col < 0)
        if col in _UPPER_SENTINELS:
            invalid_mask = invalid_mask | numeric_col.isin(_UPPER_SENTINELS[col])
        numeric_col = numeric_col.mask(invalid_mask, np.nan)
        df[col] = numeric_col
    return df


def clean_training_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the original train.csv dataset without mutating the input DataFrame or CSV.

    Steps:
    1. Copy the DataFrame and normalize categorical formatting.
    2. Remove exact duplicate records (and duplicate record_id entries if present).
    3. Fix the Central-zone km_driven unit mix-up (thousands of km -> km).
    4. Replace impossible sentinel codes with NaN for downstream imputation.
    5. Drop post-sale leakage columns such as final_price_from_rc_transfer.
    6. Preserve the target column resale_thousand_rs and drop rows with missing targets.
    """
    df = raw_df.copy()
    df = _normalize_categoricals(df)

    # Remove exact duplicate rows; if record_id remains duplicated, keep first occurrence.
    df = df.drop_duplicates().copy()
    if "record_id" in df.columns:
        df = df.drop_duplicates(subset=["record_id"], keep="first").copy()

    # Central-zone training values were recorded in thousands of kilometres, not kilometres.
    if "city_zone" in df.columns and "km_driven" in df.columns:
        df["km_driven"] = pd.to_numeric(df["km_driven"], errors="coerce")
        wrong_unit = (
            (df["city_zone"] == "Central")
            & (df["km_driven"] > 0)
            & (df["km_driven"] < 100)
        )
        df.loc[wrong_unit, "km_driven"] = df.loc[wrong_unit, "km_driven"] * 1000

    df = _replace_sentinels(df)

    # RC transfer price is only known after a sale; exclude it to prevent target leakage.
    df = df.drop(columns=LEAKAGE_COLUMNS, errors="ignore")

    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
        df = df.dropna(subset=[TARGET_COLUMN]).copy()

    return df.reset_index(drop=True)


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate, clean, and select the exact eight prediction features in fixed order.

    Used consistently across model training and future inference (API / holdout).
    Input data must already use standard kilometre units.
    """
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    features = df[FEATURE_COLUMNS].copy()
    features = _normalize_categoricals(features)
    features = _replace_sentinels(features)
    return features[FEATURE_COLUMNS].copy()


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the eight model features from the resale_thousand_rs target column."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    X = clean_features(df)
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if y.isna().any():
        raise ValueError(f"Target column '{TARGET_COLUMN}' contains missing or non-numeric values.")
    return X, y.copy()


if __name__ == "__main__":
    train = pd.read_csv("data/raw/train.csv")
    later = pd.read_csv("data/raw/later.csv")
    holdout = pd.read_csv("data/raw/holdout_features.csv")

    cleaned = clean_training_data(train)

    print("Original training shape:", train.shape)
    print("Cleaned training shape:", cleaned.shape)
    print("Duplicate rows:", cleaned.duplicated().sum())
    print(
        "Leakage column removed:",
        "final_price_from_rc_transfer" not in cleaned.columns,
    )
    print(
        "Central km median:",
        cleaned.loc[cleaned["city_zone"] == "Central", "km_driven"].median(),
    )

    assert cleaned.shape == (1000, 11)
    assert cleaned.duplicated().sum() == 0
    assert "final_price_from_rc_transfer" not in cleaned
    assert clean_training_data(cleaned).equals(cleaned)

    assert clean_features(cleaned).shape == (1000, 8)
    assert clean_features(later).shape == (300, 8)
    assert clean_features(holdout).shape == (250, 8)

    print("All cleaning checks passed!")
