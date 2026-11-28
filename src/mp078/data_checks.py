
import pandas as pd

# Load original datasets (read-only)
train = pd.read_csv("data/raw/train.csv")
later = pd.read_csv("data/raw/later.csv")
holdout = pd.read_csv("data/raw/holdout_features.csv")

numeric = [
    "age_years", "km_driven", "engine_cc",
    "owners", "service_records", "accidents"
]

print("TRAIN DATASET:", train.shape)
print("MISSING VALUES:\n", train.isna().sum())

# 1. LEAKING COLUMN
print("\n=== 1. LEAKING COLUMN ===")
print("Columns missing from holdout:")
print(set(train.columns) - set(holdout.columns))

# Investigate a column known only after a sale
print("RC transfer price vs target:")
print(train[
    ["final_price_from_rc_transfer", "resale_thousand_rs"]
].corr())

# 2. UNIT MIXUP
print("\n=== 2. UNIT MIXUP ===")
for col in numeric:
    print(f"\n{col} by city_zone:")
    print(train.groupby("city_zone")[col].agg(
        ["min", "median", "max"]
    ))

# 3. SENTINEL VALUES
print("\n=== 3. SENTINEL VALUES ===")
for col in numeric:
    print(f"\n{col}:")
    for value in [-999, -1, 999, 9999]:
        count = (train[col] == value).sum()
        if count > 0:
            print("Suspicious:", value, "Count:", count)
    print("Smallest values:", train[col].nsmallest(5).tolist())
    print("Largest values:", train[col].nlargest(5).tolist())

# 4. DUPLICATE ROWS
print("\n=== 4. DUPLICATE ROWS ===")
print("Exact extra copies:", train.duplicated().sum())
print("Repeated record IDs:",
      train["record_id"].duplicated().sum())

# 5. STUCK SENSOR
print("\n=== 5. STUCK SENSOR ===")
ordered = train.sort_values("date", kind="stable")

for col in numeric:
    # Each change in value starts a new consecutive run
    run_id = ordered[col].ne(
        ordered[col].shift()
    ).cumsum()

    runs = ordered.groupby(run_id).agg(
        value=(col, "first"),
        start=("date", "min"),
        end=("date", "max"),
        rows=(col, "size")
    )

    longest = runs.sort_values(
        "rows", ascending=False
    ).iloc[0]

    print(col, "Longest run:", longest.to_dict())

# 6. TARGET TYPOS
print("\n=== 6. TARGET TYPOS ===")
target = train["resale_thousand_rs"]
print("Target summary:\n", target.describe())
print("Highest 15 prices:")
print(target.nlargest(15).tolist())

sorted_prices = target.sort_values().reset_index(drop=True)
print("Largest gaps between sorted prices:")
print(sorted_prices.diff().nlargest(5))

# 7. SPELLING VARIANTS
print("\n=== 7. SPELLING VARIANTS ===")
for col in ["brand_tier", "city_zone"]:
    print(f"\nTraining values in {col}:")
    print(train[col].value_counts(dropna=False))
    print("Clean reference values from later.csv:")
    print(later[col].value_counts(dropna=False))

print("\n=== INITIAL INVESTIGATION COMPLETE ===")
