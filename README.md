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

Data validation and cleaning completed by Tanika Vashisht; model, service and deployment integration in progress by teammates.

## Submission

All four members contribute to one public GitHub repository and submit the same repository link individually, following the Student Handbook.
