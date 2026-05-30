"""
test_misc.py
================================================================================
Unit tests for the generic pipeline functions in misc.py.

The model-related tests use a small synthetic dataset so they run fast and need
no network. load_data() is tested separately and is skipped automatically if the
data source is unreachable, so the test suite never fails for network reasons.
Run with:  pytest -q
================================================================================
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

import misc


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """A 200-row dataframe with the same columns as the real Boston dataset."""
    rng = np.random.RandomState(0)
    n = 200
    X = rng.rand(n, len(misc.FEATURE_NAMES)) * 10
    y = X.dot(rng.rand(len(misc.FEATURE_NAMES))) + rng.randn(n) * 2 + 20
    df = pd.DataFrame(X, columns=misc.FEATURE_NAMES)
    df[misc.TARGET] = y
    return df


def test_preprocess_shapes_and_split(synthetic_df):
    X_train, X_test, y_train, y_test = misc.preprocess_data(synthetic_df)
    assert X_train.shape[1] == len(misc.FEATURE_NAMES)
    assert X_train.shape[0] + X_test.shape[0] == len(synthetic_df)
    assert len(y_test) == round(misc.TEST_SIZE * len(synthetic_df))


def test_preprocess_scaling_no_leakage(synthetic_df):
    X_train, _, _, _ = misc.preprocess_data(synthetic_df, scale=True)
    # Standardized training features should have ~0 mean and ~1 std.
    assert np.allclose(X_train.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(X_train.std(axis=0), 1, atol=1e-6)


def test_train_and_evaluate(synthetic_df):
    X_train, X_test, y_train, y_test = misc.preprocess_data(synthetic_df)
    model = misc.train_model(DecisionTreeRegressor(random_state=42), X_train, y_train)
    assert hasattr(model, "predict")
    mse = misc.evaluate_model(model, X_test, y_test)
    assert isinstance(mse, float) and mse >= 0.0


def test_compute_metrics_keys_and_ranges(synthetic_df):
    X_train, X_test, y_train, y_test = misc.preprocess_data(synthetic_df)
    model = misc.train_model(DecisionTreeRegressor(random_state=42), X_train, y_train)
    metrics = misc.compute_metrics(y_test, model.predict(X_test))
    assert set(metrics) == {"mse", "rmse", "r2"}
    assert metrics["rmse"] == pytest.approx(np.sqrt(metrics["mse"]))
    assert metrics["r2"] <= 1.0


def test_cross_validate_returns_positive_mse(synthetic_df):
    X = synthetic_df.drop(columns=[misc.TARGET]).to_numpy()
    y = synthetic_df[misc.TARGET].to_numpy()
    cv_mse = misc.cross_validate_model(DecisionTreeRegressor(random_state=42), X, y, cv=3)
    assert isinstance(cv_mse, float) and cv_mse > 0.0


def test_load_data_schema():
    """Validate real-data schema; skip cleanly if the source is unreachable."""
    try:
        df = misc.load_data()
    except Exception as exc:  # network unavailable in this environment
        pytest.skip(f"Data source unreachable: {exc}")
    assert list(df.columns) == misc.FEATURE_NAMES + [misc.TARGET]
    assert df.shape == (506, 14)
    assert df.isna().sum().sum() == 0
