"""
utils.py — Utility functions for the Credit Card Intelligence System.

Provides helpers for model persistence, plot saving, report generation,
path management, and logging configuration.
"""

import os
import json
import logging
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime


# ──────────────────────────────────────────────
# Path Configuration
# ──────────────────────────────────────────────

# Project root (two levels up from src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "plots")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "reports")


def ensure_dirs():
    """Create all required output directories if they don't exist."""
    for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR]:
        os.makedirs(d, exist_ok=True)


# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────

def setup_logger(name="credit_card_ml", level=logging.INFO):
    """Configure and return a named logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s — %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = setup_logger()


# ──────────────────────────────────────────────
# Model Persistence
# ──────────────────────────────────────────────

def save_model(model, filename, directory=None):
    """
    Save a trained model to disk using joblib.

    Parameters
    ----------
    model : object
        Trained model (sklearn estimator, pipeline, etc.)
    filename : str
        Name for the saved file (e.g. 'random_forest_fraud.pkl')
    directory : str, optional
        Directory to save in. Defaults to MODELS_DIR.

    Returns
    -------
    str : Full path to the saved file.
    """
    if directory is None:
        directory = MODELS_DIR
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    joblib.dump(model, filepath)
    logger.info(f"Model saved → {filepath}")
    return filepath


def load_model(filename, directory=None):
    """
    Load a trained model from disk.

    Parameters
    ----------
    filename : str
        Name of the saved model file.
    directory : str, optional
        Directory to load from. Defaults to MODELS_DIR.

    Returns
    -------
    object : The loaded model.
    """
    if directory is None:
        directory = MODELS_DIR
    filepath = os.path.join(directory, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model not found: {filepath}")
    model = joblib.load(filepath)
    logger.info(f"Model loaded ← {filepath}")
    return model


# ──────────────────────────────────────────────
# Plot Saving
# ──────────────────────────────────────────────

def save_plot(fig, filename, directory=None, dpi=150, tight=True):
    """
    Save a matplotlib figure to disk.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to save.
    filename : str
        Output filename (e.g. 'roc_curve_fraud.png')
    directory : str, optional
        Directory to save in. Defaults to PLOTS_DIR.
    dpi : int
        Resolution.
    tight : bool
        Whether to use tight_layout before saving.
    """
    if directory is None:
        directory = PLOTS_DIR
    os.makedirs(directory, exist_ok=True)
    if tight:
        fig.tight_layout()
    filepath = os.path.join(directory, filename)
    fig.savefig(filepath, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"Plot saved → {filepath}")
    return filepath


# ──────────────────────────────────────────────
# Report Saving
# ──────────────────────────────────────────────

def save_report(metrics_dict, filename, directory=None):
    """
    Save a metrics dictionary as a CSV report.

    Parameters
    ----------
    metrics_dict : dict
        Keys are model names, values are dicts of metric_name → value.
        Example: {'Random Forest': {'F1': 0.95, 'AUC': 0.98}}
    filename : str
        Output filename (e.g. 'fraud_model_comparison.csv')
    directory : str, optional
        Directory to save in. Defaults to REPORTS_DIR.
    """
    if directory is None:
        directory = REPORTS_DIR
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    df = pd.DataFrame(metrics_dict).T
    df.index.name = "Model"
    df.to_csv(filepath)
    logger.info(f"Report saved → {filepath}")
    return filepath


def save_metrics_json(metrics_dict, filename, directory=None):
    """Save metrics as a JSON file."""
    if directory is None:
        directory = REPORTS_DIR
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    with open(filepath, "w") as f:
        # Convert numpy types to native Python for JSON serialization
        clean = {}
        for k, v in metrics_dict.items():
            if isinstance(v, dict):
                clean[k] = {mk: float(mv) if hasattr(mv, 'item') else mv
                            for mk, mv in v.items()}
            else:
                clean[k] = float(v) if hasattr(v, 'item') else v
        json.dump(clean, f, indent=2)
    logger.info(f"Metrics JSON saved → {filepath}")
    return filepath


# ──────────────────────────────────────────────
# Miscellaneous
# ──────────────────────────────────────────────

def get_timestamp():
    """Return a formatted timestamp string for filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def print_separator(title=""):
    """Print a visual separator for console output."""
    line = "═" * 60
    if title:
        print(f"\n{line}")
        print(f"  {title}")
        print(f"{line}")
    else:
        print(f"\n{line}\n")
