"""
preprocess.py — Data preprocessing pipelines.

Handles:
- Feature scaling (StandardScaler, MinMaxScaler)
- Categorical encoding
- Train/test splitting (stratified)
- Class imbalance handling (SMOTE)
- Data cleaning for both fraud and default datasets
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from src.utils import logger, DATA_PROCESSED_DIR
import os


# ──────────────────────────────────────────────
# Fraud Dataset Preprocessing
# ──────────────────────────────────────────────

def preprocess_fraud_data(df, test_size=0.2, random_state=42, apply_smote=True):
    """
    Full preprocessing pipeline for the fraud detection dataset.

    Steps:
    1. Scale 'Amount' and 'Time' features using StandardScaler
    2. Stratified train/test split
    3. Apply SMOTE to training set (optional)

    Parameters
    ----------
    df : pd.DataFrame
        Raw fraud dataset.
    test_size : float
        Proportion for test set.
    random_state : int
        Random seed for reproducibility.
    apply_smote : bool
        Whether to apply SMOTE oversampling to training data.

    Returns
    -------
    dict with keys:
        'X_train', 'X_test', 'y_train', 'y_test',
        'X_train_smote', 'y_train_smote' (if apply_smote),
        'scaler', 'feature_names'
    """
    logger.info("Preprocessing fraud dataset...")

    # Work on a copy
    data = df.copy()

    # Scale Amount and Time
    scaler = StandardScaler()
    data["Amount_scaled"] = scaler.fit_transform(data[["Amount"]])
    data["Time_scaled"] = StandardScaler().fit_transform(data[["Time"]])

    # Drop original Amount and Time
    data = data.drop(columns=["Amount", "Time"])

    # Separate features and target
    X = data.drop(columns=["Class"])
    y = data["Class"]
    feature_names = list(X.columns)

    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info(f"  Train: {X_train.shape[0]:,} samples | Test: {X_test.shape[0]:,} samples")
    logger.info(f"  Train fraud ratio: {y_train.mean():.4f} | Test fraud ratio: {y_test.mean():.4f}")

    result = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": feature_names,
    }

    # Apply SMOTE
    if apply_smote:
        logger.info("  Applying SMOTE oversampling...")
        smote = SMOTE(random_state=random_state)
        X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
        logger.info(f"  After SMOTE: {X_train_smote.shape[0]:,} samples "
                     f"(Fraud: {y_train_smote.sum():,}, Genuine: {(~y_train_smote.astype(bool)).sum():,})")
        result["X_train_smote"] = X_train_smote
        result["y_train_smote"] = y_train_smote

    return result


# ──────────────────────────────────────────────
# Default Dataset Preprocessing
# ──────────────────────────────────────────────

def preprocess_default_data(df, test_size=0.2, random_state=42):
    """
    Full preprocessing pipeline for the UCI default dataset.

    Steps:
    1. Clean categorical variables (EDUCATION, MARRIAGE)
    2. Create encoding for categorical features
    3. Scale numerical features
    4. Stratified train/test split

    Parameters
    ----------
    df : pd.DataFrame
        Raw default dataset (already cleaned by data_loader).
    test_size : float
    random_state : int

    Returns
    -------
    dict with keys:
        'X_train', 'X_test', 'y_train', 'y_test',
        'scaler', 'feature_names', 'df_cleaned'
    """
    logger.info("Preprocessing default dataset...")

    data = df.copy()

    # ── Clean categorical variables ──
    # EDUCATION: 0, 5, 6 are undocumented → group into "others" (4)
    data["EDUCATION"] = data["EDUCATION"].replace({0: 4, 5: 4, 6: 4})

    # MARRIAGE: 0 is undocumented → group into "others" (3)
    data["MARRIAGE"] = data["MARRIAGE"].replace({0: 3})

    # ── Separate features and target ──
    target_col = "default"
    if target_col not in data.columns:
        raise ValueError(f"Target column '{target_col}' not found. Available: {list(data.columns)}")

    X = data.drop(columns=[target_col])
    y = data[target_col]

    # ── Scale all features ──
    scaler = StandardScaler()
    feature_names = list(X.columns)
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=feature_names,
        index=X.index
    )

    # ── Stratified train/test split ──
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info(f"  Train: {X_train.shape[0]:,} samples | Test: {X_test.shape[0]:,} samples")
    logger.info(f"  Train default ratio: {y_train.mean():.4f} | Test default ratio: {y_test.mean():.4f}")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": feature_names,
        "df_cleaned": data,
    }


# ──────────────────────────────────────────────
# Regression Target Engineering
# ──────────────────────────────────────────────

def create_regression_target(df):
    """
    Create a continuous regression target from the default dataset.

    Constructs a 'risk_score' based on:
    - Payment delay history (PAY_1–PAY_6)
    - Credit utilization (BILL_AMT / LIMIT_BAL)
    - Payment-to-bill ratios (PAY_AMT / BILL_AMT)

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned default dataset.

    Returns
    -------
    pd.DataFrame
        Dataset with added 'risk_score' column (0.0–1.0 range).
    """
    data = df.copy()

    # Payment delay score (higher = worse)
    pay_cols = [c for c in data.columns if c.startswith("PAY_") and "AMT" not in c]
    data["delay_score"] = data[pay_cols].clip(lower=0).mean(axis=1)

    # Credit utilization (average bill / credit limit)
    bill_cols = [c for c in data.columns if c.startswith("BILL_AMT")]
    data["credit_utilization"] = data[bill_cols].mean(axis=1) / data["LIMIT_BAL"].clip(lower=1)
    data["credit_utilization"] = data["credit_utilization"].clip(0, 5)  # cap outliers

    # Payment ratio (average payment / average bill)
    pay_amt_cols = [c for c in data.columns if c.startswith("PAY_AMT")]
    avg_bill = data[bill_cols].mean(axis=1).clip(lower=1)
    avg_pay = data[pay_amt_cols].mean(axis=1)
    data["payment_ratio"] = (avg_pay / avg_bill).clip(0, 5)

    # Composite risk score (normalized 0–1)
    from sklearn.preprocessing import MinMaxScaler
    risk_features = data[["delay_score", "credit_utilization", "payment_ratio"]].copy()
    # Invert payment_ratio (higher payment = lower risk)
    risk_features["payment_ratio"] = 1 - MinMaxScaler().fit_transform(
        risk_features[["payment_ratio"]]
    )
    risk_features["delay_score"] = MinMaxScaler().fit_transform(
        risk_features[["delay_score"]]
    )
    risk_features["credit_utilization"] = MinMaxScaler().fit_transform(
        risk_features[["credit_utilization"]]
    )

    # Weighted combination
    data["risk_score"] = (
        0.5 * risk_features["delay_score"] +
        0.3 * risk_features["credit_utilization"] +
        0.2 * risk_features["payment_ratio"]
    )

    logger.info(f"  Risk score created: mean={data['risk_score'].mean():.3f}, "
                f"std={data['risk_score'].std():.3f}")

    return data


def preprocess_regression_data(df, test_size=0.2, random_state=42):
    """
    Prepare data for regression models.

    Parameters
    ----------
    df : pd.DataFrame
        Raw default dataset.

    Returns
    -------
    dict with keys:
        'X_train', 'X_test', 'y_train', 'y_test',
        'scaler', 'feature_names'
    """
    logger.info("Preprocessing data for regression...")

    # Clean categories first
    data = df.copy()
    data["EDUCATION"] = data["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    data["MARRIAGE"] = data["MARRIAGE"].replace({0: 3})

    # Create the regression target
    data = create_regression_target(data)

    # Features: original columns minus target and engineered intermediate columns
    drop_cols = ["default", "risk_score", "delay_score", "credit_utilization", "payment_ratio"]
    drop_cols = [c for c in drop_cols if c in data.columns]
    X = data.drop(columns=drop_cols)
    y = data["risk_score"]

    # Scale features
    scaler = StandardScaler()
    feature_names = list(X.columns)
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X), columns=feature_names, index=X.index
    )

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state
    )

    logger.info(f"  Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    logger.info(f"  Target range: [{y.min():.3f}, {y.max():.3f}]")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": feature_names,
    }


# ──────────────────────────────────────────────
# Save Processed Data
# ──────────────────────────────────────────────

def save_processed_data(data_dict, prefix="data"):
    """Save processed train/test splits to CSV."""
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    for key in ["X_train", "X_test", "y_train", "y_test"]:
        if key in data_dict:
            path = os.path.join(DATA_PROCESSED_DIR, f"{prefix}_{key}.csv")
            if isinstance(data_dict[key], pd.Series):
                data_dict[key].to_csv(path, index=False, header=True)
            else:
                data_dict[key].to_csv(path, index=False)
            logger.info(f"  Saved {key} → {path}")
