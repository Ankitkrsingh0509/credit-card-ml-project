"""
train_regression.py — Regression model training for default risk prediction.

Models:
1. Linear Regression
2. Polynomial Regression
3. Ridge Regression
4. Lasso Regression
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, cross_val_score
from src.utils import logger, save_model, print_separator
from src.evaluate import evaluate_regressor


# ──────────────────────────────────────────────
# Model Definitions
# ──────────────────────────────────────────────

def get_regressors(random_state=42):
    """
    Return a dictionary of regression model instances.

    Returns
    -------
    dict : {model_name: model_instance_or_pipeline}
    """
    return {
        "Linear Regression": LinearRegression(),
        "Polynomial Regression": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("linear", LinearRegression())
        ]),
        "Ridge": Ridge(alpha=1.0, random_state=random_state),
        "Lasso": Lasso(alpha=0.01, random_state=random_state, max_iter=5000),
    }


# ──────────────────────────────────────────────
# Train All Regressors
# ──────────────────────────────────────────────

def train_all_regressors(X_train, y_train, X_test, y_test, random_state=42):
    """
    Train all regression models and evaluate on the test set.

    Parameters
    ----------
    X_train, y_train : training data
    X_test, y_test : testing data
    random_state : int

    Returns
    -------
    trained_models : dict of {name: fitted_model}
    all_metrics : dict of {name: metrics_dict}
    """
    print_separator("TRAINING REGRESSION MODELS")
    regressors = get_regressors(random_state)
    trained_models = {}
    all_metrics = {}

    for name, model in regressors.items():
        logger.info(f"\nTraining {name}...")

        model.fit(X_train, y_train)
        trained_models[name] = model

        metrics = evaluate_regressor(model, X_test, y_test, name)
        all_metrics[name] = metrics

    # Summary table
    print_separator("REGRESSION RESULTS")
    comparison = pd.DataFrame(all_metrics).T.round(4)
    comparison = comparison.sort_values("R²", ascending=False)
    print(comparison.to_string())

    return trained_models, all_metrics


# ──────────────────────────────────────────────
# Hyperparameter Tuning
# ──────────────────────────────────────────────

REGRESSION_PARAM_GRIDS = {
    "Ridge": {
        "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
    "Lasso": {
        "alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
    },
    "Polynomial Regression": {
        "poly__degree": [2, 3],
    },
}


def tune_regressor(model_name, X_train, y_train, cv=5, scoring="r2",
                    random_state=42, n_jobs=-1):
    """
    Perform GridSearchCV on a specific regressor.

    Parameters
    ----------
    model_name : str
        Must be a key in REGRESSION_PARAM_GRIDS.
    X_train, y_train : training data
    cv : int
    scoring : str
    random_state : int
    n_jobs : int

    Returns
    -------
    best_model : fitted best estimator
    cv_results : dict
    """
    if model_name not in REGRESSION_PARAM_GRIDS:
        raise ValueError(f"No param grid for '{model_name}'. "
                         f"Available: {list(REGRESSION_PARAM_GRIDS.keys())}")

    logger.info(f"\nTuning {model_name} with GridSearchCV (cv={cv})...")

    regressors = get_regressors(random_state)
    base_model = regressors[model_name]
    param_grid = REGRESSION_PARAM_GRIDS[model_name]

    grid = GridSearchCV(
        base_model, param_grid, cv=cv, scoring=scoring,
        n_jobs=n_jobs, verbose=1, refit=True
    )
    grid.fit(X_train, y_train)

    logger.info(f"  Best params: {grid.best_params_}")
    logger.info(f"  Best {scoring}: {grid.best_score_:.4f}")

    cv_results = {
        "best_params": grid.best_params_,
        "best_score": grid.best_score_,
    }

    return grid.best_estimator_, cv_results


def tune_all_regressors(X_train, y_train, X_test, y_test, cv=5, random_state=42):
    """
    Tune all regressors that have defined parameter grids.

    Returns
    -------
    tuned_models : dict
    tuned_metrics : dict
    """
    print_separator("TUNING REGRESSION MODELS")

    tuned_models = {}
    tuned_metrics = {}

    for name in REGRESSION_PARAM_GRIDS.keys():
        try:
            best_model, cv_results = tune_regressor(
                name, X_train, y_train, cv=cv, random_state=random_state
            )
            tuned_models[name] = best_model
            tuned_metrics[name] = evaluate_regressor(
                best_model, X_test, y_test, f"{name} (Tuned)"
            )
        except Exception as e:
            logger.warning(f"  Failed to tune {name}: {e}")

    return tuned_models, tuned_metrics


# ──────────────────────────────────────────────
# Save Best Models
# ──────────────────────────────────────────────

def save_regression_models(models_dict, metrics_dict, prefix="default_reg"):
    """Save all trained regression models to disk."""
    print_separator("SAVING REGRESSION MODELS")

    for name, model in models_dict.items():
        filename = f"{prefix}_{name.lower().replace(' ', '_')}.pkl"
        save_model(model, filename)

    # Save the best model
    best_name = max(metrics_dict, key=lambda k: metrics_dict[k].get("R²", -float("inf")))
    best_model = models_dict[best_name]
    save_model(best_model, f"{prefix}_best_model.pkl")
    logger.info(f"  Best regressor: {best_name}")
