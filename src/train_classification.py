"""
train_classification.py — Classification model training for fraud detection.

Trains 7 classifiers:
1. Logistic Regression
2. K-Nearest Neighbors
3. Naive Bayes (Gaussian)
4. Decision Tree
5. Random Forest
6. Support Vector Machine
7. (ANN is in train_ann.py)

Includes hyperparameter tuning via GridSearchCV.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score
from src.utils import logger, save_model, print_separator
from src.evaluate import evaluate_classifier


# ──────────────────────────────────────────────
# Model Definitions
# ──────────────────────────────────────────────

def get_classifiers(random_state=42):
    """
    Return a dictionary of classifier instances.

    Returns
    -------
    dict : {model_name: model_instance}
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=random_state, class_weight="balanced"
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=random_state, class_weight="balanced",
            n_jobs=-1
        ),
        "SVM": SVC(
            kernel="rbf", probability=True, random_state=random_state,
            class_weight="balanced"
        ),
    }


# ──────────────────────────────────────────────
# Train All Classifiers
# ──────────────────────────────────────────────

def train_all_classifiers(X_train, y_train, X_test, y_test,
                           svm_subsample=10000, random_state=42):
    """
    Train all classification models and evaluate on the test set.

    Parameters
    ----------
    X_train, y_train : training data
    X_test, y_test : testing data
    svm_subsample : int
        Number of samples to use for SVM training (full dataset is too slow).
    random_state : int

    Returns
    -------
    trained_models : dict of {name: fitted_model}
    all_metrics : dict of {name: metrics_dict}
    """
    print_separator("TRAINING CLASSIFICATION MODELS")
    classifiers = get_classifiers(random_state)
    trained_models = {}
    all_metrics = {}

    for name, model in classifiers.items():
        logger.info(f"\nTraining {name}...")

        # Subsample for SVM (too slow on full dataset)
        if name == "SVM" and len(X_train) > svm_subsample:
            logger.info(f"  Subsampling to {svm_subsample:,} for SVM...")
            idx = np.random.RandomState(random_state).choice(
                len(X_train), size=svm_subsample, replace=False
            )
            X_tr = X_train.iloc[idx] if hasattr(X_train, 'iloc') else X_train[idx]
            y_tr = y_train.iloc[idx] if hasattr(y_train, 'iloc') else y_train[idx]
        else:
            X_tr, y_tr = X_train, y_train

        # Train
        model.fit(X_tr, y_tr)
        trained_models[name] = model

        # Evaluate
        metrics = evaluate_classifier(model, X_test, y_test, name)
        all_metrics[name] = metrics

    # Summary table
    print_separator("CLASSIFICATION RESULTS")
    comparison = pd.DataFrame(all_metrics).T.round(4)
    comparison = comparison.sort_values("F1-Score", ascending=False)
    print(comparison.to_string())

    return trained_models, all_metrics


# ──────────────────────────────────────────────
# Hyperparameter Tuning
# ──────────────────────────────────────────────

PARAM_GRIDS = {
    "Logistic Regression": {
        "C": [0.01, 0.1, 1, 10],
        "penalty": ["l2"],
    },
    "KNN": {
        "n_neighbors": [3, 5, 7, 11],
        "weights": ["uniform", "distance"],
    },
    "Decision Tree": {
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
    },
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "max_features": ["sqrt", "log2"],
    },
    "SVM": {
        "C": [0.1, 1, 10],
        "kernel": ["rbf"],
        "gamma": ["scale", "auto"],
    },
}


def tune_classifier(model_name, X_train, y_train, cv=3, scoring="f1",
                     random_state=42, n_jobs=-1):
    """
    Perform GridSearchCV on a specific classifier.

    Parameters
    ----------
    model_name : str
        Must be a key in PARAM_GRIDS.
    X_train, y_train : training data
    cv : int
        Number of cross-validation folds.
    scoring : str
        Scoring metric for grid search.
    random_state : int
    n_jobs : int

    Returns
    -------
    best_model : fitted best estimator
    cv_results : dict with best params and scores
    """
    if model_name not in PARAM_GRIDS:
        raise ValueError(f"No param grid defined for '{model_name}'. "
                         f"Available: {list(PARAM_GRIDS.keys())}")

    logger.info(f"\nTuning {model_name} with GridSearchCV (cv={cv})...")

    classifiers = get_classifiers(random_state)
    base_model = classifiers[model_name]
    param_grid = PARAM_GRIDS[model_name]

    grid = GridSearchCV(
        base_model, param_grid, cv=cv, scoring=scoring,
        n_jobs=n_jobs, verbose=1, refit=True
    )
    grid.fit(X_train, y_train)

    logger.info(f"  Best params: {grid.best_params_}")
    logger.info(f"  Best {scoring}: {grid.best_score_:.4f}")

    cv_results = {
        "best_params": grid.best_params_,
        "best_score": grid.best_score_,
        "cv_results": pd.DataFrame(grid.cv_results_),
    }

    return grid.best_estimator_, cv_results


def tune_top_models(X_train, y_train, X_test, y_test, top_n=3,
                     initial_metrics=None, cv=3, random_state=42):
    """
    Tune the top-performing classifiers based on initial metrics.

    Parameters
    ----------
    initial_metrics : dict
        {model_name: {metric: value}} from initial training.
    top_n : int
        Number of top models to tune.

    Returns
    -------
    tuned_models : dict
    tuned_metrics : dict
    """
    print_separator("HYPERPARAMETER TUNING")

    if initial_metrics is None:
        # Default top models
        models_to_tune = ["Random Forest", "Logistic Regression", "Decision Tree"]
    else:
        # Sort by F1-Score and take top_n
        ranking = sorted(initial_metrics.items(),
                        key=lambda x: x[1].get("F1-Score", 0), reverse=True)
        models_to_tune = [name for name, _ in ranking[:top_n]
                         if name in PARAM_GRIDS]

    tuned_models = {}
    tuned_metrics = {}

    for name in models_to_tune:
        try:
            best_model, cv_results = tune_classifier(
                name, X_train, y_train, cv=cv, random_state=random_state
            )
            tuned_models[name] = best_model
            tuned_metrics[name] = evaluate_classifier(
                best_model, X_test, y_test, f"{name} (Tuned)"
            )
        except Exception as e:
            logger.warning(f"  Failed to tune {name}: {e}")

    return tuned_models, tuned_metrics


# ──────────────────────────────────────────────
# Cross-Validation
# ──────────────────────────────────────────────

def cross_validate_model(model, X, y, cv=5, scoring="f1"):
    """
    Perform k-fold cross-validation.

    Returns
    -------
    dict : mean and std of CV scores.
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    result = {
        "cv_mean": scores.mean(),
        "cv_std": scores.std(),
        "cv_scores": scores,
    }
    logger.info(f"  CV {scoring}: {scores.mean():.4f} ± {scores.std():.4f}")
    return result


# ──────────────────────────────────────────────
# Save Best Models
# ──────────────────────────────────────────────

def save_best_models(models_dict, metrics_dict, prefix="fraud"):
    """
    Save all trained models to disk.

    Parameters
    ----------
    models_dict : dict of {name: model}
    metrics_dict : dict of {name: metrics}
    prefix : str
        Filename prefix (e.g., 'fraud' → 'fraud_random_forest.pkl')
    """
    print_separator("SAVING MODELS")

    for name, model in models_dict.items():
        filename = f"{prefix}_{name.lower().replace(' ', '_')}.pkl"
        save_model(model, filename)

    # Also save the best model separately
    best_name = max(metrics_dict, key=lambda k: metrics_dict[k].get("F1-Score", 0))
    best_model = models_dict[best_name]
    save_model(best_model, f"{prefix}_best_model.pkl")
    logger.info(f"  Best model: {best_name}")
