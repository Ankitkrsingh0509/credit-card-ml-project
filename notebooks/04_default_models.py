# %% [markdown]
# # 04 — Default Risk Regression Models
#
# Trains and evaluates 4 regression models on the UCI default dataset:
# 1. Linear Regression
# 2. Polynomial Regression (degree=2)
# 3. Ridge Regression
# 4. Lasso Regression
#
# Target: continuous risk_score derived from payment/billing behavior.

# %% — Imports
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import load_default_data
from src.preprocess import preprocess_regression_data
from src.train_regression import (
    train_all_regressors, tune_all_regressors, save_regression_models
)
from src.evaluate import (
    evaluate_all_regressors, plot_regression_residuals,
    plot_actual_vs_predicted, plot_comparison_chart
)
from src.utils import save_report, print_separator

# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 1. Load and Preprocess Data
# ══════════════════════════════════════════════════════════

# %% — Load data
default_df = load_default_data()
reg_data = preprocess_regression_data(default_df, test_size=0.2)

X_train = reg_data["X_train"]
y_train = reg_data["y_train"]
X_test = reg_data["X_test"]
y_test = reg_data["y_test"]

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
print(f"Target range: [{y_train.min():.3f}, {y_train.max():.3f}]")
print(f"Target mean: {y_train.mean():.3f}")


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 2. Train All Regressors
# ══════════════════════════════════════════════════════════

# %% — Train models
trained_models, all_metrics = train_all_regressors(
    X_train, y_train, X_test, y_test
)


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 3. Model Evaluation & Comparison
# ══════════════════════════════════════════════════════════

# %% — Comparison table
comparison_df, _ = evaluate_all_regressors(trained_models, X_test, y_test)
print("\n=== Regression Model Comparison ===")
print(comparison_df.to_string())

# %% — Comparison charts
plot_comparison_chart(comparison_df, metric="R²",
                      title="Regression — R² Comparison",
                      filename="regression_r2_comparison.png")
plot_comparison_chart(comparison_df, metric="RMSE",
                      title="Regression — RMSE Comparison",
                      filename="regression_rmse_comparison.png")

# %% — Residual plots for each model
for name, model in trained_models.items():
    y_pred = model.predict(X_test)
    plot_regression_residuals(y_test.values, y_pred, name)
    plot_actual_vs_predicted(y_test, y_pred, name)


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 4. Hyperparameter Tuning
# ══════════════════════════════════════════════════════════

# %% — Tune models
tuned_models, tuned_metrics = tune_all_regressors(
    X_train, y_train, X_test, y_test, cv=5
)

print("\n=== Tuned Model Results ===")
if tuned_metrics:
    tuned_df = pd.DataFrame(tuned_metrics).T.round(4)
    print(tuned_df.to_string())


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 5. Save Models & Reports
# ══════════════════════════════════════════════════════════

# %% — Save
final_models = {**trained_models, **tuned_models}
final_metrics = {**all_metrics, **tuned_metrics}

save_regression_models(final_models, final_metrics, prefix="default_reg")
save_report(final_metrics, "regression_model_comparison.csv")

print("\n✅ Regression analysis complete.")
