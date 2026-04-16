"""
evaluate.py — Model evaluation and visualization.

Provides comprehensive metrics for:
- Classification (fraud detection)
- Regression (default risk)
- Clustering (customer segmentation)

Plus visualization: ROC curves, PR curves, confusion matrices,
model comparison tables.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from src.utils import logger, save_plot, save_report


# ══════════════════════════════════════════════
# CLASSIFICATION METRICS
# ══════════════════════════════════════════════

def evaluate_classifier(model, X_test, y_test, model_name="Model"):
    """
    Compute all classification metrics for a trained model.

    Parameters
    ----------
    model : fitted classifier
        Must have .predict() and .predict_proba() or .decision_function().
    X_test : array-like
    y_test : array-like
    model_name : str

    Returns
    -------
    dict : All computed metrics.
    """
    y_pred = model.predict(X_test)

    # Get probability scores
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
    else:
        y_prob = None

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
    }

    if y_prob is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_test, y_prob)
        metrics["PR-AUC"] = average_precision_score(y_test, y_prob)

    logger.info(f"  {model_name}: F1={metrics['F1-Score']:.4f}, "
                f"AUC={metrics.get('ROC-AUC', 'N/A')}")

    return metrics


def evaluate_all_classifiers(models_dict, X_test, y_test):
    """
    Evaluate multiple classifiers and return a comparison table.

    Parameters
    ----------
    models_dict : dict
        {model_name: fitted_model}
    X_test : array-like
    y_test : array-like

    Returns
    -------
    pd.DataFrame : Comparison table with all metrics.
    dict : Raw metrics dict for each model.
    """
    logger.info("Evaluating all classifiers...")
    all_metrics = {}

    for name, model in models_dict.items():
        all_metrics[name] = evaluate_classifier(model, X_test, y_test, name)

    comparison_df = pd.DataFrame(all_metrics).T
    comparison_df = comparison_df.round(4)
    comparison_df = comparison_df.sort_values("F1-Score", ascending=False)

    logger.info("\n" + comparison_df.to_string())
    return comparison_df, all_metrics


# ──────────────────────────────────────────────
# Classification Plots
# ──────────────────────────────────────────────

def plot_confusion_matrix(y_test, y_pred, model_name="Model", save=True,
                           filename=None):
    """Plot a styled confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Genuine", "Fraud"],
        yticklabels=["Genuine", "Fraud"],
        ax=ax, linewidths=1, linecolor="white",
        annot_kws={"size": 14}
    )

    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")

    if save:
        fname = filename or f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
        save_plot(fig, fname)
    return fig


def plot_roc_curves(models_dict, X_test, y_test, save=True):
    """
    Plot ROC curves for multiple classifiers on the same figure.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.Set1(np.linspace(0, 1, len(models_dict)))

    for i, (name, model) in enumerate(models_dict.items()):
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            continue

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color=colors[i], linewidth=2,
                label=f"{name} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    if save:
        save_plot(fig, "roc_curves_comparison.png")
    return fig


def plot_pr_curves(models_dict, X_test, y_test, save=True):
    """
    Plot Precision-Recall curves for multiple classifiers.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.Set2(np.linspace(0, 1, len(models_dict)))

    for i, (name, model) in enumerate(models_dict.items()):
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            continue

        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        ax.plot(recall, precision, color=colors[i], linewidth=2,
                label=f"{name} (AP = {ap:.4f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    if save:
        save_plot(fig, "pr_curves_comparison.png")
    return fig


# ══════════════════════════════════════════════
# REGRESSION METRICS
# ══════════════════════════════════════════════

def evaluate_regressor(model, X_test, y_test, model_name="Model"):
    """
    Compute regression metrics.

    Returns
    -------
    dict : MSE, MAE, RMSE, R²
    """
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    metrics = {
        "MSE": mse,
        "MAE": mae,
        "RMSE": rmse,
        "R²": r2,
    }

    logger.info(f"  {model_name}: RMSE={rmse:.4f}, R²={r2:.4f}")
    return metrics


def evaluate_all_regressors(models_dict, X_test, y_test):
    """
    Evaluate multiple regressors and return a comparison table.
    """
    logger.info("Evaluating all regressors...")
    all_metrics = {}

    for name, model in models_dict.items():
        all_metrics[name] = evaluate_regressor(model, X_test, y_test, name)

    comparison_df = pd.DataFrame(all_metrics).T
    comparison_df = comparison_df.round(4)
    comparison_df = comparison_df.sort_values("R²", ascending=False)

    logger.info("\n" + comparison_df.to_string())
    return comparison_df, all_metrics


def plot_regression_residuals(y_test, y_pred, model_name="Model", save=True):
    """Plot residual analysis for a regression model."""
    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.3, s=15, color="#4C72B0")
    axes[0].axhline(y=0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Predicted Values", fontsize=11)
    axes[0].set_ylabel("Residuals", fontsize=11)
    axes[0].set_title(f"Residuals vs Predicted — {model_name}", fontsize=12, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    # Residuals distribution
    axes[1].hist(residuals, bins=50, color="#4C72B0", alpha=0.7, edgecolor="white")
    axes[1].set_xlabel("Residuals", fontsize=11)
    axes[1].set_ylabel("Frequency", fontsize=11)
    axes[1].set_title(f"Residual Distribution — {model_name}", fontsize=12, fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    if save:
        fname = f"residuals_{model_name.lower().replace(' ', '_')}.png"
        save_plot(fig, fname)
    return fig


def plot_actual_vs_predicted(y_test, y_pred, model_name="Model", save=True):
    """Scatter plot of actual vs predicted values."""
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(y_test, y_pred, alpha=0.3, s=15, color="#4C72B0")
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Perfect prediction")

    ax.set_xlabel("Actual Values", fontsize=12)
    ax.set_ylabel("Predicted Values", fontsize=12)
    ax.set_title(f"Actual vs Predicted — {model_name}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    if save:
        fname = f"actual_vs_pred_{model_name.lower().replace(' ', '_')}.png"
        save_plot(fig, fname)
    return fig


# ══════════════════════════════════════════════
# CLUSTERING METRICS
# ══════════════════════════════════════════════

def evaluate_clustering(X, labels, model_name="K-Means"):
    """
    Compute clustering evaluation metrics.

    Returns
    -------
    dict : Silhouette Score, Inertia (if available), Number of Clusters.
    """
    n_clusters = len(np.unique(labels))
    sil_score = silhouette_score(X, labels) if n_clusters > 1 else 0

    metrics = {
        "Silhouette Score": sil_score,
        "Number of Clusters": n_clusters,
    }

    logger.info(f"  {model_name}: Silhouette={sil_score:.4f}, k={n_clusters}")
    return metrics


def plot_elbow_method(X, k_range=range(2, 11), save=True):
    """
    Plot the Elbow Method for optimal k selection.

    Parameters
    ----------
    X : array-like
        Feature matrix (ideally PCA-reduced).
    k_range : range
        Range of k values to try.

    Returns
    -------
    fig, inertias, silhouettes
    """
    inertias = []
    silhouettes = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X, labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Elbow plot
    ax1.plot(list(k_range), inertias, "bo-", linewidth=2, markersize=8)
    ax1.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax1.set_ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=12)
    ax1.set_title("Elbow Method", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    # Silhouette plot
    ax2.plot(list(k_range), silhouettes, "ro-", linewidth=2, markersize=8)
    ax2.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax2.set_ylabel("Silhouette Score", fontsize=12)
    ax2.set_title("Silhouette Analysis", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3)

    best_k = list(k_range)[np.argmax(silhouettes)]
    ax2.axvline(x=best_k, color="green", linestyle="--", alpha=0.7,
                label=f"Best k = {best_k}")
    ax2.legend(fontsize=10)

    if save:
        save_plot(fig, "elbow_silhouette_analysis.png")

    return fig, inertias, silhouettes


# ══════════════════════════════════════════════
# MODEL COMPARISON TABLE
# ══════════════════════════════════════════════

def create_comparison_table(metrics_dict, title="Model Comparison"):
    """
    Create a formatted comparison table from metrics.

    Parameters
    ----------
    metrics_dict : dict
        {model_name: {metric_name: value}}

    Returns
    -------
    pd.DataFrame
    """
    df = pd.DataFrame(metrics_dict).T
    df = df.round(4)
    df.index.name = "Model"
    return df


def plot_comparison_chart(comparison_df, metric="F1-Score", title=None, save=True,
                          filename=None):
    """
    Bar chart comparing models on a specific metric.
    """
    if metric not in comparison_df.columns:
        logger.warning(f"Metric '{metric}' not in comparison table.")
        return None

    fig, ax = plt.subplots(figsize=(10, 6))

    sorted_df = comparison_df.sort_values(metric, ascending=True)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_df)))

    bars = ax.barh(sorted_df.index, sorted_df[metric], color=colors, height=0.6)

    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{width:.4f}", ha="left", va="center", fontsize=10)

    ax.set_xlabel(metric, fontsize=12)
    ax.set_title(title or f"Model Comparison — {metric}", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    if save:
        fname = filename or f"comparison_{metric.lower().replace(' ', '_').replace('-', '_')}.png"
        save_plot(fig, fname)
    return fig
