"""Week 10: Machine Learning Foundations — starter helpers.

Fill in each function body so the tests in tests/test_models.py pass.
Do not change the function names or signatures.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split


def split_data(X, y, test_size=0.2, random_state=42):
    """Split X and y into train and test sets.

    Returns:
        X_train, X_test, y_train, y_test
    """
    raise NotImplementedError("TODO: use train_test_split")


def evaluate_regression(model, X_train, y_train, X_test, y_test):
    """Fit a regression model and evaluate it on the test set.

    Returns:
        dict with keys "mae", "rmse", "r2" (floats).
    """
    raise NotImplementedError("TODO: fit, predict, and compute the metrics")


def evaluate_classification(model, X_train, y_train, X_test, y_test):
    """Fit a classification model and evaluate it on the test set.

    Returns:
        dict with keys "accuracy", "precision", "recall", "f1" (floats).
        Use binary averaging and zero_division=0.
    """
    raise NotImplementedError("TODO: fit, predict, and compute the metrics")


def compare_models(models: dict, X, y, cv=5):
    """Compare classifiers by mean cross-validation accuracy.

    Args:
        models: dict mapping a name (str) to an unfitted classifier.
        X, y: features and labels.
        cv: number of cross-validation folds.

    Returns:
        dict mapping each name to its mean cross_val_score (accuracy).
    """
    raise NotImplementedError("TODO: run cross_val_score for each model")


def cluster_customers(X, n_clusters=3, random_state=42):
    """Cluster data with KMeans.

    Returns:
        (labels, centers) where labels is the cluster label for each row
        and centers is the array of cluster centers.
    """
    raise NotImplementedError("TODO: fit KMeans and return labels and centers")
