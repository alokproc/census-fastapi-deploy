"""
Unit tests for machine learning model training, metrics, data processing, slices, and inference.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    save_model,
    train_model,
)
from starter.ml.slices import compute_slice_metrics


@pytest.fixture(scope="module")
def synthetic_data():
    """Generates small synthetic dataset for deterministic testing."""
    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


def test_train_model(synthetic_data):
    """Test that train_model returns a fitted RandomForestClassifier."""
    X, y = synthetic_data
    model = train_model(X, y, n_estimators=10, random_state=42)

    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "classes_")
    assert len(model.classes_) == 2
    assert hasattr(model, "estimators_")
    assert len(model.estimators_) == 10


def test_inference(synthetic_data):
    """Test that inference returns predictions of the expected shape and type."""
    X, y = synthetic_data
    model = train_model(X, y, n_estimators=10, random_state=42)
    preds = inference(model, X)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == y.shape
    assert set(np.unique(preds)).issubset({0, 1})


def test_compute_model_metrics():
    """Test that compute_model_metrics calculates valid precision, recall, and F1."""
    y = np.array([0, 0, 1, 1, 1])
    preds = np.array([0, 1, 1, 1, 0])

    precision, recall, fbeta = compute_model_metrics(y, preds)

    assert isinstance(precision, float)
    assert isinstance(recall, float)
    assert isinstance(fbeta, float)

    assert pytest.approx(precision, 0.01) == 2 / 3
    assert pytest.approx(recall, 0.01) == 2 / 3
    assert pytest.approx(fbeta, 0.01) == 2 / 3


def test_process_data():
    """Test process_data with categorical and continuous features."""
    df = pd.DataFrame({
        "num1": [1.0, 2.0, 3.0, 4.0],
        "cat1": ["A", "B", "A", "B"],
        "target": ["no", "yes", "no", "yes"],
    })
    X, y, encoder, lb = process_data(
        df, categorical_features=["cat1"], label="target", training=True
    )
    assert X.shape[0] == 4
    assert len(y) == 4
    assert hasattr(encoder, "transform")
    assert hasattr(lb, "transform")

    # Test inference mode (training=False)
    X_test, y_test, _, _ = process_data(
        df,
        categorical_features=["cat1"],
        label="target",
        training=False,
        encoder=encoder,
        lb=lb,
    )
    assert X_test.shape == X.shape
    assert np.array_equal(y_test, y)


def test_save_load_model(tmp_path, synthetic_data):
    """Test that save_model and load_model serialize and deserialize properly."""
    X, y = synthetic_data
    model = train_model(X, y, n_estimators=5, random_state=42)

    save_path = tmp_path / "test_model.pkl"
    save_model(model, save_path)
    assert save_path.exists()

    loaded_model = load_model(save_path)
    assert isinstance(loaded_model, RandomForestClassifier)

    orig_preds = inference(model, X)
    loaded_preds = inference(loaded_model, X)
    np.testing.assert_array_equal(orig_preds, loaded_preds)


def test_compute_slice_metrics(tmp_path):
    """Test compute_slice_metrics outputs performance for categorical slices."""
    df = pd.DataFrame({
        "num": [10, 20, 30, 40],
        "category": ["group1", "group1", "group2", "group2"],
        "salary": ["<=50K", "<=50K", ">50K", ">50K"],
    })
    X_train, y_train, encoder, lb = process_data(
        df, categorical_features=["category"], label="salary", training=True
    )
    model = train_model(X_train, y_train, n_estimators=5, random_state=42)

    out_file = tmp_path / "test_slice_out.txt"
    results = compute_slice_metrics(
        df=df,
        slice_feature="category",
        model=model,
        encoder=encoder,
        lb=lb,
        categorical_features=["category"],
        label="salary",
        output_filepath=out_file,
    )

    assert len(results) == 2
    assert results[0]["value"] == "group1"
    assert results[1]["value"] == "group2"
    assert out_file.exists()
    content = out_file.read_text()
    assert "Performance Slices for Feature: category" in content
    assert "group1" in content
    assert "group2" in content
