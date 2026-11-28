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

**Evaluation metric:** Mean Absolute Error (MAE)

## Technology Stack

Python, Pandas, scikit-learn, DVC, MLflow, FastAPI, pytest, Docker, GitHub Actions and Kubernetes.

## Development Status

- **Stage 1 (Completed — Tanika Vashisht):** DVC setup, data quality checks (`src/mp078/data_checks.py`), initial cleaning rules, and Stage 1 `reports/findings.yaml` entries.
- **Stage 2 (Completed — Anshika):** Reproducible data cleaning & feature extraction (`src/mp078/cleaning.py`), scikit-learn regression training pipeline (`src/mp078/train.py`), MLflow experiment tracking & model registry (`src/mp078/mlflow_tracking.py`, `mlflow.db`), `params.yaml`, pinned `requirements.txt`, saved v1 artifact (`models/model.joblib`), and unit/integration tests (`tests/`).
- **Stages 3 & 4:** Service, containerization, CI/CD, Kubernetes, monitoring, retraining, and holdout predictions in progress by teammates.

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

**Selected Model:** `ridge_regression` achieved the lowest validation MAE (**4.0695** thousand Rs) and 5-fold CV MAE (**4.2476** thousand Rs), and is registered in MLflow Model Registry as:
- **Experiment Name:** `mp078-nagpur-bike-price`
- **Registered Model Name:** `mp078-bike-price-predictor`
- **Version:** `1`
- **Alias:** `@champion`

### 4. Loading the Model in Stage 3

Stage 3 (FastAPI prediction service) can load the v1 champion model either from the saved joblib artifact or directly from the MLflow Registry:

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

## Submission

All four members contribute to one public GitHub repository and submit the same repository link individually, following the Student Handbook.
