
import pandas as pd

# The exact eight inputs required by the client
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


def clean_training_data(raw_df):
    """
    Clean the original train.csv only.
    Never modifies the original DataFrame or CSV file.
    """

    # Work on a copy and remove exact duplicates
    df = raw_df.drop_duplicates().copy()

    # Central-zone training values were recorded
    # in thousands of kilometres, not kilometres.
    wrong_unit = (
        (df["city_zone"] == "Central")
        & (df["km_driven"] > 0)
        & (df["km_driven"] < 100)
    )

    df.loc[wrong_unit, "km_driven"] *= 1000

    # RC transfer price is only known after a sale.
    # It must not be used to predict resale price.
    df = df.drop(
        columns=["final_price_from_rc_transfer"],
        errors="ignore"
    )

    return df


def clean_features(df):
    """
    Select the same eight features in the same order
    for model training, API predictions and holdout.

    Input data must already use correct units.
    """

    missing = [
        col for col in FEATURE_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    return df[FEATURE_COLUMNS].copy()


if __name__ == "__main__":

    # Load all three original datasets
    train = pd.read_csv("data/raw/train.csv")
    later = pd.read_csv("data/raw/later.csv")
    holdout = pd.read_csv(
        "data/raw/holdout_features.csv"
    )

    cleaned = clean_training_data(train)

    print("Original training shape:", train.shape)
    print("Cleaned training shape:", cleaned.shape)
    print("Duplicate rows:", cleaned.duplicated().sum())

    print(
        "Leakage column removed:",
        "final_price_from_rc_transfer"
        not in cleaned.columns
    )

    print(
        "Central km median:",
        cleaned.loc[
            cleaned["city_zone"] == "Central",
            "km_driven"
        ].median()
    )

    # Verify the expected results
    assert cleaned.shape == (1000, 11)
    assert cleaned.duplicated().sum() == 0
    assert "final_price_from_rc_transfer" not in cleaned

    # Re-running must not multiply kilometres again
    assert clean_training_data(cleaned).equals(cleaned)

    # Confirm the feature schema works for all datasets
    assert clean_features(cleaned).shape == (1000, 8)
    assert clean_features(later).shape == (300, 8)
    assert clean_features(holdout).shape == (250, 8)

    print("All cleaning checks passed!")
