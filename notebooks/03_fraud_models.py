# %% [markdown]
# # 03 — Fraud Detection Classification Models
#
# Trains and evaluates 6 classical ML classifiers on the fraud dataset:
# 1. Logistic Regression
# 2. KNN
# 3. Naive Bayes
# 4. Decision Tree
# 5. Random Forest
# 6. SVM
#
# Includes hyperparameter tuning, cross-validation, and comprehensive evaluation.

# %% — Imports
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import load_fraud_data
from src.preprocess import preprocess_fraud_data
from src.train_classification import (
    train_all_classifiers, tune_top_models, save_best_models
)
from src.evaluate import (
    evaluate_all_classifiers, plot_roc_curves, plot_pr_curves,
    plot_confusion_matrix, plot_comparison_chart, create_comparison_table
)
from src.feature_engineering import get_feature_importance, plot_feature_importance
from src.utils import save_report, print_separator

# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 1. Load and Preprocess Data
# ══════════════════════════════════════════════════════════

# %% — Load data
fraud_df = load_fraud_data()
fraud_data = preprocess_fraud_data(fraud_df, test_size=0.2, apply_smote=True)

X_train = fraud_data["X_train_smote"]  # Use SMOTE-balanced training data
y_train = fraud_data["y_train_smote"]
X_test = fraud_data["X_test"]
y_test = fraud_data["y_test"]

print(f"Training set (SMOTE): {X_train.shape}")
print(f"Test set: {X_test.shape}")


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 2. Train All Classifiers
# ══════════════════════════════════════════════════════════

# %% — Train models
trained_models, all_metrics = train_all_classifiers(
    X_train, y_train, X_test, y_test, svm_subsample=10000
)


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 3. Model Evaluation & Comparison
# ══════════════════════════════════════════════════════════

# %% — Comparison table
comparison_df, _ = evaluate_all_classifiers(trained_models, X_test, y_test)
print("\n=== Model Comparison Table ===")
print(comparison_df.to_string())

# %% — ROC Curves
plot_roc_curves(trained_models, X_test, y_test)

# %% — Precision-Recall Curves
plot_pr_curves(trained_models, X_test, y_test)

# %% — Confusion matrices for top 3 models
top_3 = comparison_df.head(3).index.tolist()
for model_name in top_3:
    model = trained_models[model_name]
    y_pred = model.predict(X_test)
    plot_confusion_matrix(y_test, y_pred, model_name)

# %% — Comparison bar chart
plot_comparison_chart(comparison_df, metric="F1-Score",
                      title="Fraud Detection — F1-Score Comparison")
plot_comparison_chart(comparison_df, metric="ROC-AUC",
                      title="Fraud Detection — ROC-AUC Comparison",
                      filename="comparison_roc_auc.png")


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 4. Feature Importance (Random Forest)
# ══════════════════════════════════════════════════════════

# %% — Feature importance
if "Random Forest" in trained_models:
    rf_model = trained_models["Random Forest"]
    importance_df = get_feature_importance(
        rf_model, fraud_data["feature_names"], top_n=15
    )
    print("\n=== Top 15 Important Features ===")
    print(importance_df.to_string(index=False))
    plot_feature_importance(importance_df, "Feature Importance — Random Forest",
                            filename="fraud_feature_importance.png")


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 5. Hyperparameter Tuning
# ══════════════════════════════════════════════════════════

# %% — Tune top models
tuned_models, tuned_metrics = tune_top_models(
    X_train, y_train, X_test, y_test,
    top_n=3, initial_metrics=all_metrics, cv=3
)

print("\n=== Tuned Model Results ===")
tuned_df = pd.DataFrame(tuned_metrics).T.round(4)
print(tuned_df.to_string())


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 6. Save Models & Reports
# ══════════════════════════════════════════════════════════

# %% — Save
# Merge initial and tuned models (tuned takes priority)
final_models = {**trained_models, **tuned_models}
final_metrics = {**all_metrics, **tuned_metrics}

save_best_models(final_models, final_metrics, prefix="fraud")
save_report(final_metrics, "fraud_model_comparison.csv")

print("\n✅ Fraud classification complete. Models saved to models/.")
print("   Reports saved to outputs/reports/.")
print("   Plots saved to outputs/plots/.")
