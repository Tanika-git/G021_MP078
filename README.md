# G021 — MP078: Used Two-Wheeler Price Prediction

**SCSE3040 — MLOps Mini Project**

## Project Overview

This project aims to build an end-to-end Machine Learning Operations (MLOps) pipeline for predicting used two-wheeler resale prices in Nagpur.

The pipeline covers data validation, cleaning, version control, model training, experiment tracking, API development, containerization, continuous integration, deployment configuration, monitoring, and retraining.

## Team Members

| Name | Enrollment Number |
|---|---|
| Tanika Vashisht | S24CSEU2131 |
| Anshika | S24CSEU2136 |
| Shubham Sharma | S24CSEU0534 |
| Vishal | S24CSEU2058 |

**Faculty:** Dr. Amit Soni  
**Group:** G021  
**Problem ID:** MP078  
**Batch:** 62

## Project Objectives

- Investigate and clean the training dataset.
- Version-control datasets using DVC.
- Train and evaluate regression models using MAE.
- Track experiments and register models using MLflow.
- Provide predictions through a FastAPI service.
- Package the application using Docker.
- Automate testing using GitHub Actions.
- Prepare Kubernetes deployment configurations.
- Monitor data drift and model performance.
- Retrain and compare model versions.
- Generate final predictions for the holdout dataset.

## Dataset

| Dataset | Records | Purpose |
|---|---:|---|
| train.csv | 1,047 | Training and data-quality investigation |
| later.csv | 300 | Monitoring and retraining |
| holdout_features.csv | 250 | Final predictions |

**Prediction target:** `resale_thousand_rs`

**Evaluation metric:** Mean Absolute Error (MAE), reported in thousands of Indian rupees

## Technology Stack

Python, Pandas, scikit-learn, DVC, MLflow, FastAPI, pytest, Docker, GitHub Actions and Kubernetes.

## Development Status

- **Stage 1 (Completed — Tanika Vashisht):** Established the shared GitHub repository and DVC tracking for the original datasets. Implemented the seven data-quality investigations in `src/mp078/data_checks.py`, identified 47 duplicate records, a Central-zone mileage unit inconsistency, and the post-sale target-leakage column, and documented the verified findings in `reports/findings.yaml`. Developed the initial cleaning rules and coordinated project integration through pull-request reviews, CI checks, and final artifact verification.

- **Stage 1 (Completed — Tanika Vashisht):** Set up the shared GitHub repository and DVC tracking of the original datasets. Implemented the seven data-quality investigations in `src/mp078/data_checks.py`, identifying 47 duplicate records, a Central-zone mileage unit mismatch, and the post-sale target-leakage column. Documented results in `reports/findings.yaml`, developed initial cleaning rules, and coordinated PR reviews, CI investigation, and integration checks.
- **Stage 2 (Completed — Anshika):** Reproducible data cleaning & feature extraction (`src/mp078/cleaning.py`), scikit-learn regression training pipeline (`src/mp078/train.py`), MLflow experiment tracking & model registry (`src/mp078/mlflow_tracking.py`, `mlflow.db`), `params.yaml`, pinned `requirements.txt`, saved v1 artifact (`models/model.joblib`), and unit/integration tests (`tests/`).
- **Stage 3 (Completed — Shubham Sharma):** FastAPI prediction service (`app/main.py`), client input validation schema, structured JSON logging, Docker containerization (`Dockerfile`, `.dockerignore`), GitHub Actions CI pipeline (`.github/workflows/ci.yml`), and Kubernetes deployment/service configs (`k8s/`).
- **Stage 4 (Completed — Vishal):** Population Stability Index (PSI) drift detection (`src/mp078/monitoring.py`), v1 group-wise evaluation on `later.csv`, chronological 70/30 time-based retraining of v2 (`src/mp078/retrain.py`), v1 vs v2 check-set comparison (24.37% MAE reduction), MLflow `@champion` alias promotion to version 2, holdout predictions (`predictions/holdout_predictions.csv`), and full test suite verification (`tests/test_monitoring.py`, `tests/test_retrain.py`).

## Stage 1: Data Version Control and Quality Investigation

### Dataset tracking with DVC

The original `train.csv` and `later.csv` datasets were tracked using Data Version Control (DVC). The repository includes `data/raw/train.csv.dvc`, `data/raw/later.csv.dvc`, and `.dvc/config`.

DVC records the dataset hashes and tracking information without committing the raw training CSV files directly to Git. This helps preserve the original data and identify changes between experiments.

### Investigation of seven data-quality issues

I implemented the initial data-quality investigation in `src/mp078/data_checks.py`, covering all seven issue categories specified in the Student Handbook. The findings were recorded in `reports/findings.yaml`.

| Issue | Detected | Finding |
|---|---|---|
| Leaking column | Yes | `final_price_from_rc_transfer` |
| Unit mix-up | Yes | Central-zone mileage recorded in thousands of kilometres |
| Sentinel values | No | No relevant sentinel-value issue detected |
| Duplicate rows | Yes | 47 extra exact duplicate records |
| Stuck sensor | No | No qualifying stuck-sensor pattern detected |
| Target typos | No | No qualifying target typo pattern detected |
| Spelling variants | No | No relevant spelling-variant issue detected |

### Evidence from the original investigation

**1. Leakage check.** The post-sale column `final_price_from_rc_transfer` is absent from prediction-time inputs and has a very high correlation (approximately 0.999) with the resale target. Using it as an input would introduce target leakage and produce misleading model performance.

<img width="673" height="416" alt="image" src="https://github.com/user-attachments/assets/8f13697c-54a2-466e-9b2a-093a8f365cba" /> 

**2. Mileage-unit check.** The median `km_driven` value is 46.02 for Central, compared with 48,152 for North and 42,724 for South. This indicates the Central-zone mileage values are recorded on a different scale and require conversion to kilometres.

<img width="248" height="207" alt="image" src="https://github.com/user-attachments/assets/ed6eb55c-b06a-47de-a9b8-8309856219fc" />

**3. Duplicate-row check.** The original dataset contains 47 extra exact duplicates. Removing them reduces the training dataset from 1,047 to 1,000 records.

<img width="257" height="50" alt="image" src="https://github.com/user-attachments/assets/d5b97c74-22fe-4ba2-9ad4-c9d591e65d99" /> 

### Cleaning decisions and model inputs

Based on the investigation, the cleaning workflow removes duplicate records, multiplies the affected Central-zone mileage values by 1,000, and excludes `final_price_from_rc_transfer` from the model inputs.

The resulting prediction pipeline uses eight features: `age_years`, `km_driven`, `engine_cc`, `owners`, `service_records`, `accidents`, `brand_tier`, and `city_zone`. The prediction target remains `resale_thousand_rs`.

**4. Data cleaning verification.** The cleaning output confirms that the training dataset was reduced from 1,047 rows and 12 columns to 1,000 rows and 11 columns. It also confirms that no duplicate rows remain, the leakage column was removed, and all cleaning verification checks passed.

<img width="346" height="112" alt="image" src="https://github.com/user-attachments/assets/93bbc8d2-4113-4112-9a12-5423e8148e86" />

The seven-check investigation can be reproduced using `src/mp078/data_checks.py`. The corresponding results are documented in `reports/findings.yaml`, providing evidence beyond the screenshots.
## Stage 1: Data Quality Investigation and DVC

### Dataset version tracking

The original `train.csv` and `later.csv` are tracked through `data/raw/train.csv.dvc` and `data/raw/later.csv.dvc`; the raw CSVs themselves are excluded from Git. DVC metadata records their content hashes. Recovering the raw files on another machine still requires access to the original datasets or configured DVC storage.

### Findings from all seven checks

The investigations were implemented in `src/mp078/data_checks.py`, and the reported results are recorded in `reports/findings.yaml`.

| Issue | Found? | Evidence / conclusion |
|---|---|---|
| Leaking column | Yes | `final_price_from_rc_transfer` is post-sale information and is strongly correlated with the target. |
| Unit mix-up | Yes | Central-zone `km_driven` values were recorded in thousands of kilometres and require conversion to kilometres (`× 1000`). |
| Sentinel values | No | No qualifying sentinel-value issue was identified. |
| Duplicate rows | Yes | 47 extra exact duplicate records. |
| Stuck sensor | No | No qualifying stuck-sensor issue identified. |
| Target typos | No | No qualifying target typo issue identified. |
| Spelling variants | No | No relevant spelling-variant issue identified. |

### Evidence from the original investigation

**1. Leakage check.** The suspected post-sale feature is absent from prediction-time inputs and has a very high correlation with the resale target; it must not be used as a model feature.

![Stage 1 leakage investigation output, showing the post-sale column and target correlation](docs/images/stage1-leakage.png)

**2. Mileage-unit check.** The Central-zone median for `km_driven` is `46.02`, compared with `48,152` for North and `42,724` for South. This supports the identified scale mismatch.

![Stage 1 mileage unit comparison across city zones](docs/images/stage1-mileage.png)

**3. Duplicate-row check.** The original dataset contains 47 extra exact duplicates. Removing them gives 1,000 cleaned records from 1,047 original records.

![Stage 1 duplicate-record investigation confirming 47 extra rows](docs/images/stage1-duplicates.png)

**4. Data Cleaning Verification Results.** The cleaning process reduces the training dataset from 1,047 records to 1,000, removes the leakage column, corrects Central-zone mileage values, and passes all cleaning verification checks.

<img width="346" height="112" alt="image" src="https://github.com/user-attachments/assets/93bbc8d2-4113-4112-9a12-5423e8148e86" />

### Cleaning decisions and model inputs

The preprocessing workflow removes exact duplicates, corrects the affected Central-zone mileage values, and excludes `final_price_from_rc_transfer` to avoid target leakage. The final model uses eight input features: `age_years`, `km_driven`, `engine_cc`, `owners`, `service_records`, `accidents`, `brand_tier`, and `city_zone`; the target remains `resale_thousand_rs`.

The detailed seven-check investigation remains reproducible from `src/mp078/data_checks.py`, rather than relying on screenshots alone.

<img width="346" height="112" alt="image" src="https://github.com/user-attachments/assets/93bbc8d2-4113-4112-9a12-5423e8148e86" />


<img width="257" height="50" alt="image" src="https://github.com/user-attachments/assets/d5b97c74-22fe-4ba2-9ad4-c9d591e65d99" /> --- duplicate rows!

<img width="248" height="207" alt="image" src="https://github.com/user-attachments/assets/ed6eb55c-b06a-47de-a9b8-8309856219fc" /> ---- unit mixup!

<img width="673" height="416" alt="image" src="https://github.com/user-attachments/assets/8f13697c-54a2-466e-9b2a-093a8f365cba" /> --- leakage! 


## Stage 2: Cleaning, Training & MLflow Tracking

### 1. Run Data Cleaning Verification

```bash
python src/mp078/cleaning.py
```

`clean_training_data` removes the 47 exact duplicates (1,047 -> 1,000 rows), converts Central-zone `km_driven` values recorded in thousands of kilometres to kilometres (`* 1000`), replaces invalid sentinel codes with `NaN`, removes the post-sale leakage column `final_price_from_rc_transfer`, and preserves `resale_thousand_rs`. `clean_features` enforces the exact eight prediction-time inputs (`age_years`, `km_driven`, `engine_cc`, `owners`, `service_records`, `accidents`, `brand_tier`, `city_zone`).

### 2. Run Model Training & MLflow Experiments

```bash
# Windows PowerShell
$env:PYTHONPATH="src"; python -m mp078.train

# Linux / macOS
PYTHONPATH=src python -m mp078.train
```

Configuration is loaded from `params.yaml` via `yaml.safe_load`. All runs track to the SQLite database `mlflow.db` at the repository root (`mlflow.set_tracking_uri("sqlite:///mlflow.db")`), log `data_sha256` computed from the raw `data/raw/train.csv` (`06bdda459bc9a74402ce5630b45b3bc4e93842045bb98452b891d369d91cba05`), log evaluation metrics including `val_mae` and `cv_mae`, and serialize scikit-learn pipelines using `serialization_format="cloudpickle"`.

### 3. Model Comparison Results (v1 on Cleaned `train.csv`)

Evaluated on an 80/20 train/validation split (`random_state=42`) and 5-fold cross-validation:

| Model Configuration | Run ID | Validation MAE | 5-Fold CV MAE | Validation RMSE | Validation R² |
|---|---|---:|---:|---:|---:|
| `ridge_regression` (Selected) | `33d3fa0b6dac42adb7b1a9ff37e0849b` | **4.0695** | **4.2476** | **5.1610** | **0.9587** |
| `gradient_boosting` | `845c090a50f6474dbcb308e762abb380` | 4.4317 | 4.8642 | 5.7248 | 0.9491 |
| `random_forest` | `08cb3e000507489cabd506fc725cbec2` | 5.4400 | 6.1339 | 6.8950 | 0.9262 |
| `extra_trees` | `ad813762b6fb4f5eb58de0ae17897d7f` | 5.7174 | 6.1944 | 7.2491 | 0.9185 |

**Selected Model:** `ridge_regression` achieved the lowest validation MAE (**4.0695** thousand Rs) and 5-fold CV MAE (**4.2476** thousand Rs), and was initially registered in MLflow Model Registry as:

- **Experiment Name:** `mp078-nagpur-bike-price`
- **Registered Model Name:** `mp078-bike-price-predictor`
- **Initial Version:** `1`

### 4. Loading the Model in Stage 3

The FastAPI service loads the saved model pipeline from `models/model.joblib`. This initially contained v1; after Stage 4 promotion, it was updated to the promoted v2 pipeline. The MLflow model registry separately records version 2 as `@champion`. Loading directly through MLflow also requires the referenced model artifacts to be accessible.

```python
import joblib
model = joblib.load("models/model.joblib")
```

or via MLflow:

```python
import mlflow
import mlflow.sklearn
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/mp078-bike-price-predictor@champion")
```

Input DataFrames passed to `model.predict(...)` must contain the eight columns in `FEATURE_COLUMNS` (which `clean_features(df)` enforces).

### 5. Run Tests

```bash
pytest -v
```

## Stage 4: Monitoring, Retraining, Promotion & Holdout Predictions

### 1. Population Stability Index (PSI) Drift Monitoring

Comparing cleaned `train.csv` ($n=1,000$) to cleaned `later.csv` ($n=300$) across all six numeric features using 10 percentile-based quantile bins derived from the baseline training distribution, following the P13 methodology.

The first and last bin boundaries are extended to negative and positive infinity respectively, ensuring that out-of-range observations are included in the PSI calculation. Expected and actual proportions are clipped at $\epsilon = 10^{-6}$ to avoid zero-frequency issues.

The PSI formula is:

$$
\text{PSI} = \sum_{i=1}^{10} (A_i - E_i) \times \ln\left(\frac{A_i}{E_i}\right)
$$

Where:
- $E_i$ represents the expected proportion in bin $i$ from the cleaned training dataset.
- $A_i$ represents the actual proportion in bin $i$ from the cleaned later dataset.

| Numeric Feature | 10-Bin PSI Value | Drift Status | Note |
|---|---:|---|---|
| **`age_years`** | **`6.846339`** | **Severe Drift** ($\text{PSI} \ge 0.25$) | Most drifted feature |
| **`km_driven`** | `0.035928` | Stable ($\text{PSI} < 0.10$) | Low distribution shift |
| **`engine_cc`** | `0.024595` | Stable ($\text{PSI} < 0.10$) | Low distribution shift |
| **`owners`** | `0.022698` | Stable ($\text{PSI} < 0.10$) | Low distribution shift |
| **`service_records`** | `0.044627` | Stable ($\text{PSI} < 0.10$) | Low distribution shift |
| **`accidents`** | `0.015782` | Stable ($\text{PSI} < 0.10$) | Low distribution shift |

- **Most Drifted Feature:** **`age_years`**

### Run Drift Monitoring Independently

```bash
# PowerShell
$env:PYTHONPATH="src"; python -m mp078.monitoring

# Bash
PYTHONPATH=src python -m mp078.monitoring
```

### 2. v1 Group-Wise Evaluation (`later.csv`)

The v1 model was evaluated on cleaned `later.csv` ($n=300$) with the leakage column `final_price_from_rc_transfer` excluded and the actual target `resale_thousand_rs` evaluated.

| Segment | Sample Count ($n$) | Measured MAE (thousand Rs) |
|---|---:|---:|
| **Overall `later.csv`** | 300 | **12.1306** |
| **Zone: `Central`** | 68 | 8.5348 |
| **Zone: `North`** | 164 | 11.6451 |
| **Zone: `South`** | 68 | **16.8973** |

- **Worst Served Group:** **`South`** (MAE = 16.8973 thousand Rs).

### 3. Chronological Retraining & Model Comparison

1. **Chronological Splitting:** Cleaned `later.csv` was sorted by date (`mergesort`) into:
   - **First 70% ($n=210$, July 1 to August 11, 2026):** Combined with cleaned `train.csv` ($n=1,000$) to yield 1,210 training records for v2.
   - **Final 30% ($n=90$, August 11 to August 31, 2026):** Isolated evaluation check set. Zero records overlap between training and check sets.

2. **Model v2 Architecture:** Retrained using exact architectural parity with v1 (`Ridge(alpha=1.0)` with median imputation, `StandardScaler`, and `OneHotEncoder`).

3. **Check-Set Evaluation (Identical 90 Records):**
   - **v1 MAE on check set:** **`12.0381`** thousand Rs
   - **v2 MAE on check set:** **`9.1042`** thousand Rs
   - **Absolute MAE reduction:** **`2.9339`** thousand Rs
   - **Relative improvement:** **`24.37%`**

4. **Promotion Decision:**
   - Promotion threshold: $\ge 5.00\%$ MAE improvement.
   - Condition satisfied: $24.37\% \ge 5.00\%$.
   - **Decision: `promote`**.
   - Model v2 was registered as version 2 under `mp078-bike-price-predictor` in MLflow and assigned the **`@champion`** alias.
   - The production artifact at `models/model.joblib` was updated with the promoted v2 pipeline.

### Run Full Retraining and Promotion Pipeline

```bash
# PowerShell
$env:PYTHONPATH="src"; python -m mp078.retrain

# Bash
PYTHONPATH=src python -m mp078.retrain
```

### 4. Holdout Predictions

Predictions were generated by loading the active `@champion` model from MLflow and predicting all 250 records from `data/raw/holdout_features.csv`.

- **Output file:** `predictions/holdout_predictions.csv`
- **Format:** Exactly 250 records plus header (`record_id,prediction`).
- **Column names:** `record_id,prediction`
- **Verified record count:** 250
- **Null values:** 0
- **Record order:** Matches the original holdout dataset order.

### 5. Running the Complete Test Suite

The repository contains 25 automated tests covering API validation, data cleaning, MLflow tracking, PSI calculation, chronological splitting, group-wise evaluation, promotion rules, and holdout output integrity.

```bash
# PowerShell
$env:PYTHONPATH="src"; python -m pytest -v

# Bash
PYTHONPATH=src python -m pytest -v
```

**Latest local test result:** 25 passed.

## Submission

All four members contribute to one public GitHub repository and submit the same repository link individually, following the Student Handbook.
