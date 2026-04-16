"""
data_loader.py — Dataset loading utilities.

Handles loading and initial inspection of:
1. Credit Card Fraud Detection dataset (Kaggle / ULB)
2. Default of Credit Card Clients dataset (UCI ML Repository)
"""

import os
import pandas as pd
from src.utils import DATA_RAW_DIR, logger


# ──────────────────────────────────────────────
# Fraud Detection Dataset
# ──────────────────────────────────────────────

FRAUD_FILENAME = "creditcard.csv"


def load_fraud_data(filepath=None):
    """
    Load the Credit Card Fraud Detection dataset.

    Expected file: creditcard.csv
    Columns: Time, V1–V28 (PCA features), Amount, Class (0=genuine, 1=fraud)
    Rows: 284,807

    Parameters
    ----------
    filepath : str, optional
        Full path to the CSV. If None, looks in data/raw/.

    Returns
    -------
    pd.DataFrame
        The loaded dataframe.
    """
    if filepath is None:
        filepath = os.path.join(DATA_RAW_DIR, FRAUD_FILENAME)

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Fraud dataset not found at: {filepath}\n"
            f"Please download it from:\n"
            f"  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            f"and place 'creditcard.csv' in: {DATA_RAW_DIR}"
        )

    logger.info(f"Loading fraud dataset from {filepath}...")
    df = pd.read_csv(filepath)
    logger.info(f"Fraud dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Basic validation
    expected_cols = ["Time", "Amount", "Class"]
    for col in expected_cols:
        assert col in df.columns, f"Missing expected column: {col}"

    # Quick stats
    fraud_count = df["Class"].sum()
    genuine_count = len(df) - fraud_count
    fraud_pct = fraud_count / len(df) * 100
    logger.info(f"  Genuine: {genuine_count:,} | Fraud: {fraud_count:,} ({fraud_pct:.3f}%)")

    return df


# ──────────────────────────────────────────────
# Default of Credit Card Clients Dataset
# ──────────────────────────────────────────────

DEFAULT_FILENAMES = [
    "default_of_credit_card_clients.xls",
    "default_of_credit_card_clients.xlsx",
    "default_of_credit_card_clients.csv",
    "UCI_Credit_Card.csv",
]


def load_default_data(filepath=None):
    """
    Load the UCI Default of Credit Card Clients dataset.

    Expected columns (after cleaning):
        ID, LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
        PAY_0–PAY_6, BILL_AMT1–BILL_AMT6, PAY_AMT1–PAY_AMT6,
        default.payment.next.month (target)

    Parameters
    ----------
    filepath : str, optional
        Full path to the file. If None, searches data/raw/ for known filenames.

    Returns
    -------
    pd.DataFrame
        The loaded and cleaned dataframe.
    """
    if filepath is None:
        filepath = _find_default_file()

    if filepath is None or not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Default dataset not found in: {DATA_RAW_DIR}\n"
            f"Please download it from:\n"
            f"  https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients\n"
            f"  OR https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset\n"
            f"and place it in: {DATA_RAW_DIR}\n"
            f"Accepted filenames: {DEFAULT_FILENAMES}"
        )

    logger.info(f"Loading default dataset from {filepath}...")

    # Handle different file formats
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(filepath)
    elif ext in (".xls", ".xlsx"):
        # UCI original has header in row 1 (row 0 is a meta-header)
        try:
            df = pd.read_excel(filepath, header=1)
        except Exception:
            df = pd.read_excel(filepath, header=0)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    # Clean up column names
    df = _clean_default_columns(df)

    logger.info(f"Default dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Quick stats
    if "default" in df.columns:
        default_count = df["default"].sum()
        nondefault_count = len(df) - default_count
        default_pct = default_count / len(df) * 100
        logger.info(f"  Non-default: {nondefault_count:,} | Default: {default_count:,} ({default_pct:.1f}%)")

    return df


def _find_default_file():
    """Search data/raw/ for a known default dataset filename."""
    for name in DEFAULT_FILENAMES:
        path = os.path.join(DATA_RAW_DIR, name)
        if os.path.exists(path):
            return path
    return None


def _clean_default_columns(df):
    """
    Standardize column names for the UCI default dataset.

    Handles variations in column naming across different download sources.
    """
    # Drop the ID column if present
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    elif "id" in df.columns:
        df = df.drop(columns=["id"])

    # Rename the target column to a consistent name
    target_candidates = [
        "default.payment.next.month",
        "default payment next month",
        "DEFAULT_PAYMENT_NEXT_MONTH",
        "Y",
    ]
    for candidate in target_candidates:
        if candidate in df.columns:
            df = df.rename(columns={candidate: "default"})
            break

    # Rename PAY_0 to PAY_1 for consistency (some versions use PAY_0)
    if "PAY_0" in df.columns:
        df = df.rename(columns={"PAY_0": "PAY_1"})

    return df


# ──────────────────────────────────────────────
# Dataset Inspection
# ──────────────────────────────────────────────

def inspect_dataset(df, name="Dataset"):
    """
    Print a comprehensive summary of a dataset.

    Parameters
    ----------
    df : pd.DataFrame
    name : str
        Display name for the dataset.
    """
    print(f"\n{'═' * 60}")
    print(f"  {name}")
    print(f"{'═' * 60}")
    print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"\nColumn Types:")
    print(df.dtypes.value_counts().to_string())
    print(f"\nMissing Values: {df.isnull().sum().sum()}")
    print(f"\nBasic Statistics:")
    print(df.describe().round(2).to_string())
    print(f"\nFirst 5 rows:")
    print(df.head().to_string())
    print(f"{'═' * 60}\n")
