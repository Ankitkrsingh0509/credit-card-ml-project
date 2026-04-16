"""
train_ann.py — Artificial Neural Network for fraud detection.

Builds a Keras Sequential ANN with:
- Dense layers with ReLU activation
- Dropout regularization
- Early stopping
- Model checkpoint
- Training history visualization
- Comparison with classical ML models
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Suppress TensorFlow warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score
)
from src.utils import logger, save_plot, MODELS_DIR, print_separator
from src.evaluate import evaluate_classifier


# ──────────────────────────────────────────────
# ANN Model Architecture
# ──────────────────────────────────────────────

def build_ann(input_dim, architecture="default", learning_rate=0.001):
    """
    Build a Keras Sequential ANN for binary classification.

    Parameters
    ----------
    input_dim : int
        Number of input features.
    architecture : str
        'default' — standard architecture
        'deep' — deeper network with more layers
    learning_rate : float

    Returns
    -------
    keras.Model : Compiled model.
    """
    model = Sequential(name="FraudDetection_ANN")

    if architecture == "default":
        model.add(Dense(64, activation="relu", input_shape=(input_dim,), name="dense_1"))
        model.add(BatchNormalization(name="bn_1"))
        model.add(Dropout(0.3, name="dropout_1"))

        model.add(Dense(32, activation="relu", name="dense_2"))
        model.add(BatchNormalization(name="bn_2"))
        model.add(Dropout(0.2, name="dropout_2"))

        model.add(Dense(16, activation="relu", name="dense_3"))
        model.add(Dropout(0.1, name="dropout_3"))

    elif architecture == "deep":
        model.add(Dense(128, activation="relu", input_shape=(input_dim,), name="dense_1"))
        model.add(BatchNormalization(name="bn_1"))
        model.add(Dropout(0.4, name="dropout_1"))

        model.add(Dense(64, activation="relu", name="dense_2"))
        model.add(BatchNormalization(name="bn_2"))
        model.add(Dropout(0.3, name="dropout_2"))

        model.add(Dense(32, activation="relu", name="dense_3"))
        model.add(Dropout(0.2, name="dropout_3"))

        model.add(Dense(16, activation="relu", name="dense_4"))
        model.add(Dropout(0.1, name="dropout_4"))

    # Output layer
    model.add(Dense(1, activation="sigmoid", name="output"))

    # Compile
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc"),
                 keras.metrics.Precision(name="precision"),
                 keras.metrics.Recall(name="recall")]
    )

    return model


# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────

def get_callbacks(patience=5, model_path=None):
    """
    Get training callbacks.

    Parameters
    ----------
    patience : int
        Early stopping patience.
    model_path : str
        Path to save best model checkpoint.

    Returns
    -------
    list of keras.callbacks.Callback
    """
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),
    ]

    if model_path is None:
        model_path = os.path.join(MODELS_DIR, "ann_best_checkpoint.keras")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    callbacks.append(ModelCheckpoint(
        filepath=model_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=0
    ))

    return callbacks


def train_ann(X_train, y_train, X_test, y_test,
              architecture="default", epochs=50, batch_size=256,
              learning_rate=0.001, patience=5, class_weight=None,
              verbose=1):
    """
    Train the ANN model.

    Parameters
    ----------
    X_train, y_train : training data
    X_test, y_test : testing data (used as validation)
    architecture : str
        'default' or 'deep'
    epochs : int
    batch_size : int
    learning_rate : float
    patience : int
        Early stopping patience.
    class_weight : dict, optional
        {0: weight_0, 1: weight_1} for imbalanced classes.
        If None, will be auto-computed.
    verbose : int

    Returns
    -------
    dict with keys:
        'model', 'history', 'metrics', 'y_pred', 'y_prob'
    """
    print_separator("TRAINING ANN MODEL")

    input_dim = X_train.shape[1]
    model = build_ann(input_dim, architecture, learning_rate)

    logger.info(f"Architecture: {architecture}")
    logger.info(f"Input dim: {input_dim}")
    logger.info(f"Epochs: {epochs}, Batch size: {batch_size}")
    model.summary(print_fn=logger.info)

    # Auto-compute class weights if not provided
    if class_weight is None:
        y_array = np.array(y_train)
        n_neg = np.sum(y_array == 0)
        n_pos = np.sum(y_array == 1)
        if n_pos > 0 and n_neg / n_pos > 3:  # significant imbalance
            total = n_neg + n_pos
            class_weight = {
                0: total / (2 * n_neg),
                1: total / (2 * n_pos)
            }
            logger.info(f"Auto class weights: {class_weight}")

    # Callbacks
    callbacks = get_callbacks(patience)

    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=verbose
    )

    # Predict
    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    # Metrics
    metrics = {
        "Accuracy": float(np.mean(y_pred == y_test)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_test, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_test, y_prob)),
        "PR-AUC": float(average_precision_score(y_test, y_prob)),
    }

    logger.info(f"\nANN Results:")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}")

    # Save model
    model_path = os.path.join(MODELS_DIR, "fraud_ann_model.keras")
    model.save(model_path)
    logger.info(f"ANN model saved → {model_path}")

    return {
        "model": model,
        "history": history,
        "metrics": metrics,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


# ──────────────────────────────────────────────
# Training History Visualization
# ──────────────────────────────────────────────

def plot_training_history(history, save=True):
    """
    Plot training and validation loss/accuracy curves.

    Parameters
    ----------
    history : keras.callbacks.History
        Training history object.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(history.history["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(history.history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].set_title("Training & Validation Loss", fontsize=14, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # AUC (if available)
    if "auc" in history.history:
        axes[1].plot(history.history["auc"], label="Train AUC", linewidth=2)
        axes[1].plot(history.history["val_auc"], label="Val AUC", linewidth=2)
        axes[1].set_ylabel("AUC", fontsize=12)
        axes[1].set_title("Training & Validation AUC", fontsize=14, fontweight="bold")
    else:
        axes[1].plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
        axes[1].plot(history.history["val_accuracy"], label="Val Accuracy", linewidth=2)
        axes[1].set_ylabel("Accuracy", fontsize=12)
        axes[1].set_title("Training & Validation Accuracy", fontsize=14, fontweight="bold")

    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    if save:
        save_plot(fig, "ann_training_history.png")
    return fig


# ──────────────────────────────────────────────
# ANN vs Classical ML Comparison
# ──────────────────────────────────────────────

def compare_ann_with_ml(ann_metrics, ml_metrics_dict, save=True):
    """
    Create a comparison table and chart: ANN vs classical ML models.

    Parameters
    ----------
    ann_metrics : dict
        ANN evaluation metrics.
    ml_metrics_dict : dict
        {model_name: metrics_dict} from classical ML models.

    Returns
    -------
    pd.DataFrame : Comparison table.
    fig : comparison chart.
    """
    print_separator("ANN vs CLASSICAL ML COMPARISON")

    all_metrics = dict(ml_metrics_dict)
    all_metrics["ANN (Deep Learning)"] = ann_metrics

    comparison_df = pd.DataFrame(all_metrics).T
    comparison_df = comparison_df.round(4)
    comparison_df = comparison_df.sort_values("F1-Score", ascending=False)

    print(comparison_df.to_string())

    # Plot comparison
    fig, ax = plt.subplots(figsize=(12, 6))

    metrics_to_plot = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    available_metrics = [m for m in metrics_to_plot if m in comparison_df.columns]

    x = np.arange(len(comparison_df))
    width = 0.18
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    for i, metric in enumerate(available_metrics):
        ax.bar(x + i * width, comparison_df[metric], width,
               label=metric, color=colors[i], alpha=0.85)

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("ANN vs Classical ML — Performance Comparison",
                fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * (len(available_metrics) - 1) / 2)
    ax.set_xticklabels(comparison_df.index, rotation=30, ha="right", fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.1)

    if save:
        save_plot(fig, "ann_vs_ml_comparison.png")

    return comparison_df, fig
