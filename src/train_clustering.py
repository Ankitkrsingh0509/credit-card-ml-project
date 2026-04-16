"""
train_clustering.py — Unsupervised learning for customer segmentation.

Models:
- K-Means Clustering
- PCA for dimensionality reduction and visualization

Provides cluster profiling and business insight generation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples
from src.utils import logger, save_model, save_plot, print_separator
from src.evaluate import plot_elbow_method, evaluate_clustering


# ──────────────────────────────────────────────
# K-Means Clustering Pipeline
# ──────────────────────────────────────────────

def find_optimal_k(X, k_range=range(2, 11)):
    """
    Find the optimal number of clusters using Elbow + Silhouette methods.

    Parameters
    ----------
    X : array-like
        Scaled feature matrix.
    k_range : range
        Range of k values to evaluate.

    Returns
    -------
    optimal_k : int
        Best k based on silhouette score.
    fig : matplotlib figure
    details : dict with inertias and silhouette scores
    """
    logger.info("Finding optimal k for K-Means...")

    inertias = []
    silhouettes = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        inertias.append(kmeans.inertia_)
        sil = silhouette_score(X, labels)
        silhouettes.append(sil)
        logger.info(f"  k={k}: Inertia={kmeans.inertia_:.1f}, Silhouette={sil:.4f}")

    optimal_k = list(k_range)[np.argmax(silhouettes)]
    logger.info(f"  Optimal k = {optimal_k} (Silhouette = {max(silhouettes):.4f})")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(list(k_range), inertias, "bo-", linewidth=2, markersize=8)
    ax1.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax1.set_ylabel("Inertia", fontsize=12)
    ax1.set_title("Elbow Method", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    ax2.plot(list(k_range), silhouettes, "ro-", linewidth=2, markersize=8)
    ax2.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax2.set_ylabel("Silhouette Score", fontsize=12)
    ax2.set_title("Silhouette Analysis", fontsize=14, fontweight="bold")
    ax2.axvline(x=optimal_k, color="green", linestyle="--", alpha=0.7,
                label=f"Best k = {optimal_k}")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    save_plot(fig, "elbow_silhouette_analysis.png")

    return optimal_k, fig, {"inertias": inertias, "silhouettes": silhouettes}


def train_kmeans(X, n_clusters, random_state=42):
    """
    Train K-Means clustering model.

    Parameters
    ----------
    X : array-like
        Scaled feature matrix.
    n_clusters : int

    Returns
    -------
    kmeans : fitted KMeans model
    labels : cluster assignments
    metrics : dict with evaluation metrics
    """
    logger.info(f"Training K-Means with k={n_clusters}...")

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X)

    metrics = evaluate_clustering(X, labels, "K-Means")
    metrics["Inertia"] = kmeans.inertia_

    return kmeans, labels, metrics


# ──────────────────────────────────────────────
# PCA Visualization of Clusters
# ──────────────────────────────────────────────

def visualize_clusters_pca(X, labels, n_components=2, save=True):
    """
    Reduce data to 2D/3D using PCA and visualize clusters.

    Parameters
    ----------
    X : array-like
        Original or scaled feature matrix.
    labels : array-like
        Cluster assignments.
    n_components : int
        2 or 3 for visualization.

    Returns
    -------
    fig : matplotlib figure
    pca_result : PCA transformed data
    """
    logger.info(f"Visualizing clusters in {n_components}D PCA space...")

    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)

    unique_labels = np.unique(labels)
    colors = plt.cm.Set2(np.linspace(0, 1, len(unique_labels)))

    if n_components == 2:
        fig, ax = plt.subplots(figsize=(10, 8))

        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(
                X_pca[mask, 0], X_pca[mask, 1],
                c=[colors[i]], label=f"Cluster {label}",
                alpha=0.6, s=30, edgecolors="white", linewidth=0.5
            )

        # Plot centroids
        pca_centroids = pca.transform(
            KMeans(n_clusters=len(unique_labels), random_state=42, n_init=10)
            .fit(X).cluster_centers_
        )
        ax.scatter(
            pca_centroids[:, 0], pca_centroids[:, 1],
            c="black", marker="X", s=200, linewidths=2,
            edgecolors="white", label="Centroids", zorder=5
        )

        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)", fontsize=12)
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)", fontsize=12)
        ax.set_title("Customer Segments — PCA 2D Projection", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    elif n_components == 3:
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection="3d")

        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(
                X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
                c=[colors[i]], label=f"Cluster {label}",
                alpha=0.6, s=20
            )

        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.set_zlabel(f"PC3 ({pca.explained_variance_ratio_[2]:.1%})")
        ax.set_title("Customer Segments — PCA 3D Projection", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)

    if save:
        save_plot(fig, f"cluster_pca_{n_components}d.png")

    return fig, X_pca


# ──────────────────────────────────────────────
# Cluster Profiling
# ──────────────────────────────────────────────

def profile_clusters(df, labels, feature_cols=None):
    """
    Generate descriptive profiles for each cluster.

    Parameters
    ----------
    df : pd.DataFrame
        Original (unscaled) data.
    labels : array-like
        Cluster assignments.
    feature_cols : list, optional
        Columns to include in profiling. If None, uses all numeric columns.

    Returns
    -------
    pd.DataFrame : Cluster profiles with mean values for each feature.
    """
    logger.info("Generating cluster profiles...")

    data = df.copy()
    data["Cluster"] = labels

    if feature_cols is None:
        feature_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        if "Cluster" in feature_cols:
            feature_cols.remove("Cluster")

    # Mean profile per cluster
    profiles = data.groupby("Cluster")[feature_cols].mean().round(2)

    # Add cluster size
    cluster_sizes = data["Cluster"].value_counts().sort_index()
    profiles.insert(0, "Size", cluster_sizes.values)
    profiles.insert(1, "Percentage", (cluster_sizes.values / len(data) * 100).round(1))

    logger.info(f"\nCluster Profiles:\n{profiles.to_string()}")
    return profiles


def plot_cluster_profiles(profiles, features_to_plot=None, save=True):
    """
    Visualize cluster profiles as a grouped bar chart.

    Parameters
    ----------
    profiles : pd.DataFrame
        Output of profile_clusters().
    features_to_plot : list, optional
        Subset of features to visualize.
    """
    if features_to_plot is None:
        # Select the most interesting features
        exclude = ["Size", "Percentage", "Cluster"]
        features_to_plot = [c for c in profiles.columns if c not in exclude][:8]

    n_features = len(features_to_plot)
    n_cols = min(4, n_features)
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    colors = plt.cm.Set2(np.linspace(0, 1, len(profiles)))

    for i, feature in enumerate(features_to_plot):
        ax = axes[i]
        ax.bar(
            profiles.index.astype(str),
            profiles[feature],
            color=colors[:len(profiles)],
            edgecolor="white", linewidth=0.5
        )
        ax.set_title(feature, fontsize=11, fontweight="bold")
        ax.set_xlabel("Cluster")
        ax.grid(axis="y", alpha=0.3)

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Cluster Profiles — Feature Comparison", fontsize=14, fontweight="bold", y=1.02)

    if save:
        save_plot(fig, "cluster_profiles.png")
    return fig


# ──────────────────────────────────────────────
# Full Clustering Pipeline
# ──────────────────────────────────────────────

def run_clustering_pipeline(df, feature_cols=None, k_range=range(2, 11),
                             random_state=42):
    """
    Execute the full clustering pipeline:
    1. Scale features
    2. Find optimal k
    3. Train K-Means
    4. Visualize clusters (PCA)
    5. Profile clusters

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned default dataset.
    feature_cols : list, optional
        Columns to use for clustering. If None, uses all numeric columns.
    k_range : range

    Returns
    -------
    dict with keys:
        'kmeans', 'labels', 'optimal_k', 'scaler', 'profiles',
        'metrics', 'X_scaled'
    """
    print_separator("CUSTOMER SEGMENTATION PIPELINE")

    data = df.copy()

    # Select features
    if feature_cols is None:
        exclude_cols = ["default", "ID", "id"]
        feature_cols = [c for c in data.select_dtypes(include=[np.number]).columns
                       if c not in exclude_cols]

    X = data[feature_cols].values

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    logger.info(f"Features: {len(feature_cols)} | Samples: {len(X_scaled):,}")

    # Find optimal k
    optimal_k, elbow_fig, details = find_optimal_k(X_scaled, k_range)

    # Train final model
    kmeans, labels, metrics = train_kmeans(X_scaled, optimal_k, random_state)

    # Visualize
    vis_fig, X_pca = visualize_clusters_pca(X_scaled, labels, n_components=2)

    # Profile clusters
    profiles = profile_clusters(data, labels, feature_cols)
    plot_cluster_profiles(profiles)

    # Save model
    save_model(kmeans, "clustering_kmeans.pkl")
    save_model(scaler, "clustering_scaler.pkl")

    return {
        "kmeans": kmeans,
        "labels": labels,
        "optimal_k": optimal_k,
        "scaler": scaler,
        "profiles": profiles,
        "metrics": metrics,
        "X_scaled": X_scaled,
        "X_pca": X_pca,
        "feature_cols": feature_cols,
    }
