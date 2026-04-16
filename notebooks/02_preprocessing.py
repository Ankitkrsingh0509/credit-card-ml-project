# %% [markdown]
# # 02 — Data Preprocessing
#
# Demonstrates preprocessing pipelines for both datasets:
# - Feature scaling (StandardScaler)
# - Categorical cleaning
# - SMOTE oversampling for fraud data
# - Train/test splitting
# - Regression target engineering

# %% — Imports
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_fraud_data, load_default_data
from src.preprocess import (
    preprocess_fraud_data, preprocess_default_data,
    preprocess_regression_data, create_regression_target,
    save_processed_data
)
from src.utils import save_plot, print_separator

sns.set_style("whitegrid")

# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 1. Fraud Dataset Preprocessing
# ══════════════════════════════════════════════════════════

# %% — Load and preprocess
fraud_df = load_fraud_data()
fraud_data = preprocess_fraud_data(fraud_df, test_size=0.2, apply_smote=True)

print(f"\nOriginal training data:")
print(f"  X_train shape: {fraud_data['X_train'].shape}")
print(f"  Class distribution:\n{fraud_data['y_train'].value_counts().to_string()}")

print(f"\nAfter SMOTE:")
print(f"  X_train_smote shape: {fraud_data['X_train_smote'].shape}")
print(f"  Class distribution:\n{fraud_data['y_train_smote'].value_counts().to_string()}")

# %% — Visualize SMOTE effect
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Before SMOTE
counts_before = fraud_data["y_train"].value_counts()
ax1.bar(["Genuine", "Fraud"], counts_before.values, color=["#4C72B0", "#DD8452"])
ax1.set_title("Before SMOTE", fontsize=14, fontweight="bold")
ax1.set_ylabel("Count")
for i, v in enumerate(counts_before.values):
    ax1.text(i, v + 500, f"{v:,}", ha="center", fontsize=10)

# After SMOTE
counts_after = fraud_data["y_train_smote"].value_counts()
ax2.bar(["Genuine", "Fraud"], counts_after.values, color=["#4C72B0", "#DD8452"])
ax2.set_title("After SMOTE", fontsize=14, fontweight="bold")
ax2.set_ylabel("Count")
for i, v in enumerate(counts_after.values):
    ax2.text(i, v + 500, f"{v:,}", ha="center", fontsize=10)

fig.suptitle("Class Balance — SMOTE Effect", fontsize=16, fontweight="bold", y=1.02)
save_plot(fig, "smote_effect.png")
plt.show()

# %% — Feature scaling visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Before scaling (raw Amount)
axes[0].hist(fraud_df["Amount"], bins=80, color="#4C72B0", alpha=0.7, edgecolor="white")
axes[0].set_title("Before Scaling — Amount", fontsize=14, fontweight="bold")
axes[0].set_xlabel("Amount ($)")
axes[0].set_xlim(0, 500)

# After scaling
axes[1].hist(fraud_data["X_train"]["Amount_scaled"], bins=80, color="#55A868", alpha=0.7, edgecolor="white")
axes[1].set_title("After StandardScaler — Amount", fontsize=14, fontweight="bold")
axes[1].set_xlabel("Scaled Amount")

save_plot(fig, "scaling_effect_amount.png")
plt.show()


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 2. Default Dataset Preprocessing
# ══════════════════════════════════════════════════════════

# %% — Load and preprocess
default_df = load_default_data()
default_data = preprocess_default_data(default_df, test_size=0.2)

print(f"\nDefault dataset preprocessed:")
print(f"  X_train shape: {default_data['X_train'].shape}")
print(f"  X_test shape: {default_data['X_test'].shape}")
print(f"  Features: {default_data['feature_names']}")

# %% — Show cleaned categorical distributions
cleaned_df = default_data["df_cleaned"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, col, title in zip(
    axes, ["EDUCATION", "MARRIAGE", "SEX"],
    ["Education (Cleaned)", "Marriage (Cleaned)", "Gender"]
):
    counts = cleaned_df[col].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values,
           color=plt.cm.Set2(np.linspace(0, 1, len(counts))), edgecolor="white")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Count")

save_plot(fig, "default_cleaned_categories.png")
plt.show()


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 3. Regression Target Engineering
# ══════════════════════════════════════════════════════════

# %% — Create risk score
risk_df = create_regression_target(default_df)
reg_data = preprocess_regression_data(default_df)

print(f"\nRegression target (risk_score):")
print(risk_df["risk_score"].describe().round(4).to_string())

# %% — Risk score distribution
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.hist(risk_df["risk_score"], bins=60, color="#4C72B0", alpha=0.7, edgecolor="white")
ax1.set_xlabel("Risk Score", fontsize=12)
ax1.set_ylabel("Frequency", fontsize=12)
ax1.set_title("Risk Score Distribution", fontsize=14, fontweight="bold")

# Risk score by default status
for cls, color, label in [(0, "#55A868", "Non-Default"), (1, "#C44E52", "Default")]:
    subset = risk_df[risk_df["default"] == cls]
    ax2.hist(subset["risk_score"], bins=40, alpha=0.6, color=color, label=label, edgecolor="white")
ax2.set_xlabel("Risk Score", fontsize=12)
ax2.set_ylabel("Frequency", fontsize=12)
ax2.set_title("Risk Score by Default Status", fontsize=14, fontweight="bold")
ax2.legend(fontsize=12)

save_plot(fig, "risk_score_distribution.png")
plt.show()


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 4. Save Processed Data
# ══════════════════════════════════════════════════════════

# %% — Save all splits
save_processed_data(fraud_data, prefix="fraud")
save_processed_data(default_data, prefix="default")
save_processed_data(reg_data, prefix="regression")

print("\n✅ Preprocessing complete. Processed data saved to data/processed/.")
