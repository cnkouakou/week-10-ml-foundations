"""Tests for Week 10 helpers in models.py."""

import numpy as np
import pytest
from sklearn.datasets import load_iris, make_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from models import (
    cluster_customers,
    compare_models,
    evaluate_classification,
    evaluate_regression,
    split_data,
)


def test_split_data_shapes_and_sizes():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
    assert len(X_test) == 30
    assert len(y_test) == 30
    assert len(X_train) == 120
    assert len(y_train) == 120
    assert X_train.shape[1] == X.shape[1]


def test_split_data_is_reproducible():
    X, y = load_iris(return_X_y=True)
    first = split_data(X, y, random_state=7)
    second = split_data(X, y, random_state=7)
    for a, b in zip(first, second):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_evaluate_regression_keys_and_ranges():
    X, y = make_regression(n_samples=200, n_features=5, noise=10.0, random_state=42)
    X_train, X_test, y_train, y_test = split_data(X, y, random_state=42)
    results = evaluate_regression(LinearRegression(), X_train, y_train, X_test, y_test)
    assert set(results.keys()) == {"mae", "rmse", "r2"}
    assert results["mae"] >= 0
    assert results["rmse"] >= results["mae"]
    assert results["r2"] <= 1.0
    # A linear model on linear data with modest noise should fit well.
    assert results["r2"] > 0.8


def test_evaluate_classification_keys_and_ranges():
    X, y = load_iris(return_X_y=True)
    # Make it binary: class 0 vs the rest.
    y_binary = (y > 0).astype(int)
    X_train, X_test, y_train, y_test = split_data(X, y_binary, random_state=42)
    results = evaluate_classification(
        LogisticRegression(max_iter=1000), X_train, y_train, X_test, y_test
    )
    assert set(results.keys()) == {"accuracy", "precision", "recall", "f1"}
    for value in results.values():
        assert 0.0 <= value <= 1.0
    assert results["accuracy"] > 0.8


def test_compare_models_returns_all_names_with_valid_scores():
    X, y = load_iris(return_X_y=True)
    models = {
        "logistic": LogisticRegression(max_iter=1000),
        "tree": DecisionTreeClassifier(random_state=42),
    }
    scores = compare_models(models, X, y, cv=5)
    assert set(scores.keys()) == {"logistic", "tree"}
    for value in scores.values():
        assert 0.0 <= value <= 1.0
    assert scores["logistic"] > 0.8


def test_cluster_customers_labels_and_centers():
    rng = np.random.RandomState(42)
    blob_a = rng.normal(loc=[0.0, 0.0], scale=0.3, size=(40, 2))
    blob_b = rng.normal(loc=[10.0, 10.0], scale=0.3, size=(40, 2))
    X = np.vstack([blob_a, blob_b])
    labels, centers = cluster_customers(X, n_clusters=2, random_state=42)
    assert len(labels) == 80
    assert set(np.unique(labels)) == {0, 1}
    assert centers.shape == (2, 2)
    # The two blobs are far apart, so each blob should land in one cluster.
    assert len(set(labels[:40])) == 1
    assert len(set(labels[40:])) == 1
    assert labels[0] != labels[-1]
