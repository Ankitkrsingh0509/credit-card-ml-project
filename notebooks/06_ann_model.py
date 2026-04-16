# %% [markdown]
# # 06 — ANN Model for Fraud Detection
#
# Build and train a deep learning ANN using Keras/TensorFlow
# for fraud detection, then compare with classical ML models.
#
# Architecture:
# - Input → Dense(64) → BN → Dropout(0.3)
# - → Dense(32) → BN → Dropout(0.2)
# - → Dense(16) → Dropout(0.1)
# - → Dense(1, sigmoid)

# %% — Imports
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import load_fraud_data
from src.preprocess import preprocess_fraud_data
from src.train_ann import (
    build_ann, train_ann, plot_training_history, compare_ann_with_ml
)
from src.train_classification import train_all_classifiers
from src.evaluate import plot_confusion_matrix
from src.utils import print_separator, save_report

# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 1. Load and Preprocess Data
# ══════════════════════════════════════════════════════════

# %% — Load data
fraud_df = load_fraud_data()
fraud_data = preprocess_fraud_data(fraud_df, test_size=0.2, apply_smote=True)

X_train = fraud_data["X_train_smote"]
y_train = fraud_data["y_train_smote"]
X_test = fraud_data["X_test"]
y_test = fraud_data["y_test"]

print(f"Training (SMOTE): {X_train.shape}")
print(f"Testing: {X_test.shape}")


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 2. Build and Train ANN
# ══════════════════════════════════════════════════════════

# %% — Model summary
model_preview = build_ann(input_dim=X_train.shape[1], architecture="default")
model_preview.summary()

# %% — Train
ann_result = train_ann(
    X_train, y_train, X_test, y_test,
    architecture="default",
    epochs=50,
    batch_size=256,
    learning_rate=0.001,
    patience=5,
    verbose=1
)

print("\n=== ANN Metrics ===")
for k, v in ann_result["metrics"].items():
    print(f"  {k}: {v:.4f}")


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 3. Training History
# ══════════════════════════════════════════════════════════

# %% — Plot history
plot_training_history(ann_result["history"])

# %% — Confusion matrix
plot_confusion_matrix(y_test, ann_result["y_pred"], "ANN",
                       filename="confusion_matrix_ann.png")


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 4. Compare ANN with Classical ML
# ══════════════════════════════════════════════════════════

# %% — Train classical models for comparison
print_separator("TRAINING CLASSICAL MODELS FOR COMPARISON")
ml_models, ml_metrics = train_all_classifiers(
    X_train, y_train, X_test, y_test, svm_subsample=10000
)

# %% — Compare
comparison_df, comparison_fig = compare_ann_with_ml(
    ann_result["metrics"], ml_metrics
)

print("\n=== Full Comparison (ANN vs Classical ML) ===")
print(comparison_df.to_string())

# %% — Save report
save_report(
    {**ml_metrics, "ANN": ann_result["metrics"]},
    "ann_vs_ml_comparison.csv"
)


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 5. Deep Architecture (Optional)
# ══════════════════════════════════════════════════════════

# %% — Train deeper model
print_separator("TRAINING DEEP ANN MODEL")
ann_deep = train_ann(
    X_train, y_train, X_test, y_test,
    architecture="deep",
    epochs=50,
    batch_size=256,
    learning_rate=0.0005,
    patience=7,
    verbose=1
)

print("\n=== Deep ANN Metrics ===")
for k, v in ann_deep["metrics"].items():
    print(f"  {k}: {v:.4f}")

# %% — Compare default vs deep
print("\n=== Default vs Deep Architecture ===")
comparison = pd.DataFrame({
    "Default ANN": ann_result["metrics"],
    "Deep ANN": ann_deep["metrics"],
}).round(4)
print(comparison.T.to_string())

print("\n✅ ANN training and comparison complete.")
