# %% [markdown]
# # 01 — Exploratory Data Analysis (EDA)
#
# This notebook performs exploratory data analysis on both datasets:
# 1. **Credit Card Fraud Detection** (Kaggle / ULB) — 284,807 transactions
# 2. **Default of Credit Card Clients** (UCI) — 30,000 customers

# %% — Imports
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_loader import load_fraud_data, load_default_data, inspect_dataset
from src.utils import save_plot

# Display settings
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 120)
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100

# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 1. Fraud Detection Dataset
# ══════════════════════════════════════════════════════════

# %% — Load fraud data
fraud_df = load_fraud_data()
inspect_dataset(fraud_df, "Credit Card Fraud Detection")

# %% — Shape and info
print(f"Shape: {fraud_df.shape}")
print(f"\nData types:\n{fraud_df.dtypes.value_counts()}")
print(f"\nMissing values: {fraud_df.isnull().sum().sum()}")

# %% — Class distribution
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Count plot
class_counts = fraud_df["Class"].value_counts()
colors = ["#4C72B0", "#DD8452"]
ax1.bar(["Genuine (0)", "Fraud (1)"], class_counts.values, color=colors, edgecolor="white")
ax1.set_title("Transaction Class Distribution", fontsize=14, fontweight="bold")
ax1.set_ylabel("Count", fontsize=12)
for i, v in enumerate(class_counts.values):
    ax1.text(i, v + 1000, f"{v:,}", ha="center", fontsize=11)

# Percentage pie chart
ax2.pie(class_counts.values, labels=["Genuine", "Fraud"],
        autopct="%1.3f%%", colors=colors, startangle=90,
        textprops={"fontsize": 12})
ax2.set_title("Class Percentage", fontsize=14, fontweight="bold")

save_plot(fig, "fraud_class_distribution.png")
plt.show()

# %% — Feature distributions (Amount and Time)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Amount distribution
axes[0].hist(fraud_df["Amount"], bins=100, color="#4C72B0", alpha=0.7, edgecolor="white")
axes[0].set_xlabel("Transaction Amount ($)", fontsize=12)
axes[0].set_ylabel("Frequency", fontsize=12)
axes[0].set_title("Transaction Amount Distribution", fontsize=14, fontweight="bold")
axes[0].set_xlim(0, 1000)

# Time distribution
axes[1].hist(fraud_df["Time"], bins=100, color="#55A868", alpha=0.7, edgecolor="white")
axes[1].set_xlabel("Time (seconds from start)", fontsize=12)
axes[1].set_ylabel("Frequency", fontsize=12)
axes[1].set_title("Transaction Time Distribution", fontsize=14, fontweight="bold")

save_plot(fig, "fraud_amount_time_distribution.png")
plt.show()

# %% — Amount by class
fig, ax = plt.subplots(figsize=(10, 6))
for cls, color, label in [(0, "#4C72B0", "Genuine"), (1, "#DD8452", "Fraud")]:
    subset = fraud_df[fraud_df["Class"] == cls]
    ax.hist(subset["Amount"], bins=80, alpha=0.6, color=color, label=label, edgecolor="white")
ax.set_xlabel("Amount ($)", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("Transaction Amount by Class", fontsize=14, fontweight="bold")
ax.set_xlim(0, 500)
ax.legend(fontsize=12)
save_plot(fig, "fraud_amount_by_class.png")
plt.show()

# %% — Correlation heatmap (PCA features)
fig, ax = plt.subplots(figsize=(16, 12))
corr = fraud_df.drop(columns=["Time"]).corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, ax=ax,
            annot=False, linewidths=0.3, vmin=-1, vmax=1)
ax.set_title("Correlation Heatmap — Fraud Dataset", fontsize=14, fontweight="bold")
save_plot(fig, "fraud_correlation_heatmap.png")
plt.show()

# %% — Descriptive statistics
print("\n=== Fraud Transactions Statistics ===")
print(fraud_df[fraud_df["Class"] == 1].describe().round(2).to_string())
print("\n=== Genuine Transactions Statistics ===")
print(fraud_df[fraud_df["Class"] == 0].describe()[["Amount"]].round(2).to_string())


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 2. Default of Credit Card Clients Dataset
# ══════════════════════════════════════════════════════════

# %% — Load default data
default_df = load_default_data()
inspect_dataset(default_df, "Default of Credit Card Clients")

# %% — Target distribution
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

target_counts = default_df["default"].value_counts()
colors = ["#55A868", "#C44E52"]

ax1.bar(["Non-Default (0)", "Default (1)"], target_counts.values, color=colors, edgecolor="white")
ax1.set_title("Default Class Distribution", fontsize=14, fontweight="bold")
ax1.set_ylabel("Count", fontsize=12)
for i, v in enumerate(target_counts.values):
    ax1.text(i, v + 200, f"{v:,}", ha="center", fontsize=11)

ax2.pie(target_counts.values, labels=["Non-Default", "Default"],
        autopct="%1.1f%%", colors=colors, startangle=90, textprops={"fontsize": 12})
ax2.set_title("Default Percentage", fontsize=14, fontweight="bold")

save_plot(fig, "default_class_distribution.png")
plt.show()

# %% — Categorical features distribution
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, col, title, labels in zip(
    axes,
    ["SEX", "EDUCATION", "MARRIAGE"],
    ["Gender", "Education Level", "Marital Status"],
    [
        {1: "Male", 2: "Female"},
        {1: "Grad School", 2: "University", 3: "High School", 4: "Others"},
        {1: "Married", 2: "Single", 3: "Others"},
    ]
):
    counts = default_df[col].value_counts().sort_index()
    ax.bar([labels.get(k, str(k)) for k in counts.index], counts.values,
           color=plt.cm.Set2(np.linspace(0, 1, len(counts))), edgecolor="white")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Count", fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

save_plot(fig, "default_categorical_distributions.png")
plt.show()

# %% — Age distribution by default status
fig, ax = plt.subplots(figsize=(10, 6))
for cls, color, label in [(0, "#55A868", "Non-Default"), (1, "#C44E52", "Default")]:
    subset = default_df[default_df["default"] == cls]
    ax.hist(subset["AGE"], bins=40, alpha=0.6, color=color, label=label, edgecolor="white")
ax.set_xlabel("Age", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("Age Distribution by Default Status", fontsize=14, fontweight="bold")
ax.legend(fontsize=12)
save_plot(fig, "default_age_distribution.png")
plt.show()

# %% — Credit limit distribution
fig, ax = plt.subplots(figsize=(10, 6))
for cls, color, label in [(0, "#55A868", "Non-Default"), (1, "#C44E52", "Default")]:
    subset = default_df[default_df["default"] == cls]
    ax.hist(subset["LIMIT_BAL"], bins=50, alpha=0.6, color=color, label=label, edgecolor="white")
ax.set_xlabel("Credit Limit (NT$)", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("Credit Limit by Default Status", fontsize=14, fontweight="bold")
ax.legend(fontsize=12)
save_plot(fig, "default_credit_limit_distribution.png")
plt.show()

# %% — Correlation heatmap
fig, ax = plt.subplots(figsize=(16, 12))
corr = default_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, ax=ax,
            annot=False, linewidths=0.3, vmin=-1, vmax=1)
ax.set_title("Correlation Heatmap — Default Dataset", fontsize=14, fontweight="bold")
save_plot(fig, "default_correlation_heatmap.png")
plt.show()

# %% — Payment delay heatmap
pay_cols = [c for c in default_df.columns if c.startswith("PAY_") and "AMT" not in c]
if pay_cols:
    fig, ax = plt.subplots(figsize=(10, 6))
    pay_data = default_df.groupby("default")[pay_cols].mean()
    sns.heatmap(pay_data, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax,
                linewidths=1, linecolor="white")
    ax.set_title("Average Payment Delay by Default Status", fontsize=14, fontweight="bold")
    ax.set_ylabel("Default Status")
    save_plot(fig, "default_payment_delay_heatmap.png")
    plt.show()

# %% [markdown]
# ## 3. Summary
#
# ### Fraud Dataset:
# - Extremely imbalanced (0.17% fraud)
# - 28 PCA features + Amount + Time
# - No missing values
# - Will need SMOTE or class weighting
#
# ### Default Dataset:
# - Moderately imbalanced (~22% default)
# - Rich demographics + billing/payment features
# - Some undocumented category values cleaned
# - Good for regression and clustering

print("\n✅ EDA complete. Check outputs/plots/ for saved visualizations.")
