"""
feature_engineering.py — Feature engineering and dimensionality reduction.

Provides:
- PCA transformation and visualization
- Feature importance extraction
- Correlation analysis
- Custom feature creation for the default dataset
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from src.utils import logger, save_plot


# ──────────────────────────────────────────────
# PCA — Dimensionality Reduction
# ──────────────────────────────────────────────

def apply_pca(X, n_components=2, random_state=42):
    """
    Apply PCA dimensionality reduction.

    Parameters
    ----------
    X : array-like
        Feature matrix.
    n_components : int or float
        Number of components (int) or variance ratio to retain (float < 1).
    random_state : int

    Returns
    -------
    dict with keys:
        'X_pca' : transformed data (np.ndarray)
        'pca' : fitted PCA object
        'explained_variance' : array of explained variance ratios
        'cumulative_variance' : cumulative explained variance
    """
    logger.info(f"Applying PCA with n_components={n_components}...")

    pca = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca.fit_transform(X)

    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    logger.info(f"  Components: {pca.n_components_}")
    logger.info(f"  Total variance explained: {cumulative[-1]:.4f}")

    return {
        "X_pca": X_pca,
        "pca": pca,
        "explained_variance": explained,
        "cumulative_variance": cumulative,
    }


def plot_pca_variance(pca_result, max_components=20, save=True):
    """
    Plot explained variance by PCA components.

    Shows both individual and cumulative explained variance.
    """
    explained = pca_result["explained_variance"][:max_components]
    cumulative = pca_result["cumulative_variance"][:max_components]
    n = len(explained)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Bar chart for individual variance
    color1 = "#4C72B0"
    color2 = "#DD8452"
    ax1.bar(range(1, n + 1), explained, alpha=0.7, color=color1, label="Individual")
    ax1.set_xlabel("Principal Component", fontsize=12)
    ax1.set_ylabel("Explained Variance Ratio", fontsize=12, color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)

    # Line chart for cumulative variance
    ax2 = ax1.twinx()
    ax2.plot(range(1, n + 1), cumulative, "o-", color=color2, linewidth=2, label="Cumulative")
    ax2.set_ylabel("Cumulative Explained Variance", fontsize=12, color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.axhline(y=0.95, color="red", linestyle="--", alpha=0.5, label="95% threshold")

    fig.suptitle("PCA — Explained Variance Analysis", fontsize=14, fontweight="bold")
    fig.legend(loc="lower right", bbox_to_anchor=(0.88, 0.15))

    if save:
        save_plot(fig, "pca_explained_variance.png")
    return fig


def plot_pca_2d(X_pca, labels, title="PCA — 2D Projection", save=True, filename="pca_2d.png"):
    """
    Scatter plot of data in 2D PCA space, colored by labels.

    Parameters
    ----------
    X_pca : np.ndarray, shape (n_samples, 2+)
        PCA-transformed data.
    labels : array-like
        Class or cluster labels for coloring.
    title : str
    save : bool
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    unique_labels = np.unique(labels)
    colors = plt.cm.Set2(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = labels == label
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=[colors[i]], label=f"Class {label}",
            alpha=0.6, s=20, edgecolors="none"
        )

    ax.set_xlabel("PC1", fontsize=12)
    ax.set_ylabel("PC2", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    if save:
        save_plot(fig, filename)
    return fig


# ──────────────────────────────────────────────
# Feature Importance
# ──────────────────────────────────────────────

def get_feature_importance(model, feature_names, top_n=15):
    """
    Extract feature importance from a tree-based model.

    Parameters
    ----------
    model : fitted estimator
        Must have .feature_importances_ attribute.
    feature_names : list of str
    top_n : int
        Number of top features to return.

    Returns
    -------
    pd.DataFrame
        Sorted feature importance table.
    """
    if not hasattr(model, "feature_importances_"):
        raise AttributeError("Model does not have feature_importances_. "
                           "Use a tree-based model or permutation_importance.")

    importance = model.feature_importances_
    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    }).sort_values("Importance", ascending=False).head(top_n)

    df = df.reset_index(drop=True)
    return df


def plot_feature_importance(importance_df, title="Feature Importance", save=True,
                            filename="feature_importance.png"):
    """
    Horizontal bar chart of feature importance.
    """
    fig, ax = plt.subplots(figsize=(10, max(6, len(importance_df) * 0.4)))

    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(importance_df)))
    bars = ax.barh(
        importance_df["Feature"][::-1],
        importance_df["Importance"][::-1],
        color=colors
    )

    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{width:.4f}", ha="left", va="center", fontsize=9)

    if save:
        save_plot(fig, filename)
    return fig


def compute_permutation_importance(model, X, y, feature_names, n_repeats=10,
                                    random_state=42, top_n=15):
    """
    Compute permutation-based feature importance (model-agnostic).

    Parameters
    ----------
    model : fitted estimator
    X : array-like
    y : array-like
    feature_names : list of str
    n_repeats : int
    random_state : int
    top_n : int

    Returns
    -------
    pd.DataFrame
        Sorted importance table with mean and std.
    """
    logger.info("Computing permutation importance...")
    result = permutation_importance(
        model, X, y, n_repeats=n_repeats,
        random_state=random_state, scoring="f1"
    )

    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance_Mean": result.importances_mean,
        "Importance_Std": result.importances_std,
    }).sort_values("Importance_Mean", ascending=False).head(top_n)

    df = df.reset_index(drop=True)
    return df


# ──────────────────────────────────────────────
# Correlation Analysis
# ──────────────────────────────────────────────

def plot_correlation_matrix(df, title="Correlation Matrix", figsize=(14, 12),
                            save=True, filename="correlation_matrix.png"):
    """
    Plot a correlation heatmap.
    """
    fig, ax = plt.subplots(figsize=figsize)

    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    sns.heatmap(
        corr, mask=mask, annot=False, cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, square=True,
        linewidths=0.5, ax=ax,
        cbar_kws={"shrink": 0.8, "label": "Correlation"}
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)

    if save:
        save_plot(fig, filename)
    return fig


def get_top_correlations(df, target_col, top_n=10):
    """
    Get features most correlated with a target column.

    Returns
    -------
    pd.Series
        Sorted absolute correlations with the target.
    """
    corr = df.corr()[target_col].drop(target_col)
    return corr.abs().sort_values(ascending=False).head(top_n)
