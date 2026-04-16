# %% [markdown]
# # 05 — Customer Segmentation (Clustering)
#
# Apply K-Means clustering and PCA for customer segmentation
# on the UCI default dataset.
#
# Steps:
# 1. Select and scale features
# 2. Find optimal k (Elbow + Silhouette)
# 3. Train K-Means
# 4. PCA visualization
# 5. Cluster profiling

# %% — Imports
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import load_default_data
from src.train_clustering import (
    run_clustering_pipeline, find_optimal_k, train_kmeans,
    visualize_clusters_pca, profile_clusters, plot_cluster_profiles
)
from src.feature_engineering import apply_pca, plot_pca_variance, plot_pca_2d
from src.utils import print_separator

# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 1. Load Data
# ══════════════════════════════════════════════════════════

# %% — Load
default_df = load_default_data()
print(f"Dataset shape: {default_df.shape}")


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 2. Run Full Clustering Pipeline
# ══════════════════════════════════════════════════════════

# %% — Full pipeline
clustering_result = run_clustering_pipeline(
    default_df, k_range=range(2, 11)
)

print(f"\nOptimal k: {clustering_result['optimal_k']}")
print(f"Silhouette Score: {clustering_result['metrics']['Silhouette Score']:.4f}")
print(f"\nCluster sizes: {np.bincount(clustering_result['labels'])}")


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 3. PCA Analysis
# ══════════════════════════════════════════════════════════

# %% — Full PCA analysis
pca_result = apply_pca(clustering_result["X_scaled"], n_components=10)
plot_pca_variance(pca_result, max_components=10)

# 2D visualization
plot_pca_2d(
    clustering_result["X_pca"],
    clustering_result["labels"],
    title="Customer Segments — 2D PCA",
    filename="customer_segments_2d.png"
)


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 4. Cluster Profiles
# ══════════════════════════════════════════════════════════

# %% — Display profiles
profiles = clustering_result["profiles"]
print("\n=== Cluster Profiles ===")
print(profiles.to_string())

# %% — Key features to visualize
key_features = ["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"]
available_features = [f for f in key_features if f in profiles.columns]
if available_features:
    plot_cluster_profiles(profiles, features_to_plot=available_features)


# ══════════════════════════════════════════════════════════
# %% [markdown]
# ## 5. Business Insights
# ══════════════════════════════════════════════════════════

# %% — Interpret clusters
print_separator("BUSINESS INSIGHTS")

print("\nCustomer Segment Analysis:")
for cluster_id in range(clustering_result["optimal_k"]):
    row = profiles.loc[cluster_id]
    print(f"\n  📊 Cluster {cluster_id} ({int(row['Size']):,} customers, {row['Percentage']}%):")

    if "LIMIT_BAL" in profiles.columns:
        print(f"     Credit Limit: NT${row['LIMIT_BAL']:,.0f}")
    if "AGE" in profiles.columns:
        print(f"     Average Age: {row['AGE']:.1f}")
    if "BILL_AMT1" in profiles.columns:
        print(f"     Latest Bill: NT${row['BILL_AMT1']:,.0f}")

# %% — Default rate by cluster
labels = clustering_result["labels"]
data_with_clusters = default_df.copy()
data_with_clusters["Cluster"] = labels

if "default" in data_with_clusters.columns:
    default_by_cluster = data_with_clusters.groupby("Cluster")["default"].mean()
    print("\n  Default Rate by Cluster:")
    for cluster_id, rate in default_by_cluster.items():
        print(f"    Cluster {cluster_id}: {rate:.1%}")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.Set2(np.linspace(0, 1, len(default_by_cluster)))
    ax.bar(default_by_cluster.index.astype(str), default_by_cluster.values * 100,
           color=colors, edgecolor="white")
    ax.set_xlabel("Cluster", fontsize=12)
    ax.set_ylabel("Default Rate (%)", fontsize=12)
    ax.set_title("Default Rate by Customer Segment", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    from src.utils import save_plot
    save_plot(fig, "default_rate_by_cluster.png")
    plt.show()

print("\n✅ Clustering analysis complete.")
