"""
misc.py
================================================================================
Generic, model-agnostic helper functions for the MLOps Assignment 1 pipeline.

Design goal
-----------
Every step of the workflow (data loading, preprocessing, training, testing,
cross-validation, reporting) is a small, reusable function with no knowledge of
*which* model is being used. Because of this, train.py (DecisionTreeRegressor)
and train2.py (KernelRidge) call the EXACT SAME functions and differ only in the
one line that creates the estimator. That is the core requirement of this
assignment: a single pipeline that can train any scikit-learn regressor.

All tunable settings live in the CONFIG block so behaviour is reproducible and
controlled from one place.
================================================================================
"""

from __future__ import annotations

import io
import os
import urllib.request
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------- #
# CONFIG — single source of truth for reproducibility
# --------------------------------------------------------------------------- #
DATA_URL: str = "http://lib.stat.cmu.edu/datasets/boston"
LOCAL_CSV: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "boston.csv")
FEATURE_NAMES = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
    "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT",
]
TARGET: str = "MEDV"
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5


# --------------------------------------------------------------------------- #
# 1. DATA LOADING
# --------------------------------------------------------------------------- #
def _assemble_from_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the dataframe from the CMU raw format (records span 2 rows)."""
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    df = pd.DataFrame(data, columns=FEATURE_NAMES)
    df[TARGET] = target
    return df


def _load_from_cmu(timeout: int = 30, retries: int = 3) -> pd.DataFrame:
    """Original CMU StatLib source (the method the assignment specifies). Uses an
    explicit timeout + retry so a transient network blip does not fail it."""
    last_error: Exception | None = None
    for _ in range(retries):
        try:
            request = urllib.request.Request(
                DATA_URL, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                text = response.read().decode("utf-8")
            raw_df = pd.read_csv(
                io.StringIO(text), sep=r"\s+", skiprows=22, header=None
            )
            return _assemble_from_raw(raw_df)
        except Exception as exc:  # noqa: BLE001 - retry on any network/parse error
            last_error = exc
    raise RuntimeError(f"CMU download failed after {retries} attempts") from last_error


def _load_from_openml() -> pd.DataFrame:
    """Same canonical Boston dataset from OpenML, used if CMU is unreachable."""
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(name="boston", version=1, as_frame=True)
    features = bunch.data.apply(pd.to_numeric, errors="coerce")
    if set(FEATURE_NAMES).issubset(features.columns):
        features = features.reindex(columns=FEATURE_NAMES)
    df = features.copy()
    df[TARGET] = pd.to_numeric(bunch.target, errors="coerce").to_numpy()
    return df


def _is_valid(df: pd.DataFrame) -> bool:
    """A loaded dataframe must have the expected columns to be trusted."""
    return list(df.columns) == FEATURE_NAMES + [TARGET] and len(df) > 0


def load_data() -> pd.DataFrame:
    """
    Load the Boston Housing dataset as a DataFrame (13 features + 'MEDV' target).

    Strategy (download-and-cache, for full reproducibility):
      1. If a committed local copy (boston.csv) exists, use it. This makes the
         pipeline fast, offline-capable, and reliable in CI where the external
         data servers may be temporarily unreachable.
      2. Otherwise download from the original CMU source recommended by the
         scikit-learn docs (with an OpenML fallback), then cache it to boston.csv
         so subsequent runs are reproducible.
    """
    # 1. Prefer the committed local copy.
    if os.path.exists(LOCAL_CSV):
        try:
            df = pd.read_csv(LOCAL_CSV)
            if _is_valid(df):
                return df
        except Exception:  # noqa: BLE001 - fall through to a fresh download
            pass

    # 2. Download from source, then cache.
    try:
        df = _load_from_cmu()
    except Exception as cmu_error:  # noqa: BLE001
        try:
            df = _load_from_openml()
        except Exception as openml_error:  # noqa: BLE001
            raise RuntimeError(
                f"Could not load the dataset. CMU error: {cmu_error}; "
                f"OpenML fallback error: {openml_error}"
            ) from openml_error

    try:
        df.to_csv(LOCAL_CSV, index=False)  # cache for reproducibility
    except Exception:  # noqa: BLE001 - caching is best-effort
        pass
    return df


# --------------------------------------------------------------------------- #
# 2. PREPROCESSING
# --------------------------------------------------------------------------- #
def preprocess_data(
    df: pd.DataFrame,
    target_col: str = TARGET,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split a dataframe into train/test sets and (optionally) standardize features.

    Generic: works for any dataframe with a named target column. The scaler is
    fit on the TRAINING data only and then applied to the test data, which
    prevents information leakage. Scaling is essential for kernel models such as
    KernelRidge and harmless for tree models.

    Returns
    -------
    (X_train, X_test, y_train, y_test) as numpy arrays.
    """
    X = df.drop(columns=[target_col]).to_numpy()
    y = df[target_col].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


# --------------------------------------------------------------------------- #
# 3. TRAINING
# --------------------------------------------------------------------------- #
def train_model(model: Any, X_train: np.ndarray, y_train: np.ndarray) -> Any:
    """Fit any scikit-learn compatible regressor and return the fitted model."""
    model.fit(X_train, y_train)
    return model


# --------------------------------------------------------------------------- #
# 4. TESTING / EVALUATION
# --------------------------------------------------------------------------- #
def evaluate_model(model: Any, X_test: np.ndarray, y_test: np.ndarray) -> float:
    """
    Evaluate a fitted regressor on the test set and return its Mean Squared Error.

    MSE is itself the average of the squared prediction errors, so this is the
    'average MSE score on the test set' the assignment asks for. Lower is better.
    """
    y_pred = model.predict(X_test)
    return float(mean_squared_error(y_test, y_pred))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return a richer metric set (MSE, RMSE, R^2) for the comparison report."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "r2": float(r2_score(y_true, y_pred))}


def cross_validate_model(
    model: Any, X: np.ndarray, y: np.ndarray, cv: int = CV_FOLDS, scale: bool = True
) -> float:
    """
    Return the average MSE across `cv` folds of cross-validation.

    More stable than a single train/test split. Scaling is applied inside each
    fold via a Pipeline so there is no leakage. Generic across estimators.
    """
    estimator = make_pipeline(StandardScaler(), model) if scale else model
    neg_mse = cross_val_score(estimator, X, y, cv=cv, scoring="neg_mean_squared_error")
    return float(-neg_mse.mean())


# --------------------------------------------------------------------------- #
# 5. REPORTING (formatting only — keeps train.py / train2.py DRY)
# --------------------------------------------------------------------------- #
def print_report(
    model_name: str, test_mse: float, cv_mse: float, metrics: Dict[str, float] | None = None
) -> None:
    """Pretty-print a result block for one model."""
    line = "=" * 56
    print(line)
    print(f" Model                 : {model_name}")
    print(f" Test-set MSE          : {test_mse:.4f}      <-- average MSE")
    print(f" Average MSE (5-fold)  : {cv_mse:.4f}")
    if metrics is not None:
        print(f" Test-set RMSE         : {metrics['rmse']:.4f}")
        print(f" Test-set R^2          : {metrics['r2']:.4f}")
    print(line)
