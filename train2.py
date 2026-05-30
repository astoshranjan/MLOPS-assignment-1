"""
train2.py
================================================================================
Trains and evaluates a KernelRidge model on the Boston Housing dataset.

It reuses the EXACT SAME generic functions from misc.py that train.py uses; only
the estimator created in step 3 changes. An RBF kernel is used because the
features are standardized in preprocess_data, which suits kernel methods well.
================================================================================
"""

from sklearn.kernel_ridge import KernelRidge

from misc import (
    compute_metrics,
    cross_validate_model,
    evaluate_model,
    load_data,
    preprocess_data,
    print_report,
    train_model,
)

MODEL_NAME = "KernelRidge"


def _build_model() -> KernelRidge:
    return KernelRidge(kernel="rbf", alpha=1.0, gamma=0.1)


def main() -> None:
    # 1. Load the data
    df = load_data()

    # 2. Preprocess (split + scale)
    X_train, X_test, y_train, y_test = preprocess_data(df)

    # 3. Train
    model = train_model(_build_model(), X_train, y_train)

    # 4. Test / evaluate on the held-out set
    test_mse = evaluate_model(model, X_test, y_test)
    metrics = compute_metrics(y_test, model.predict(X_test))

    # 5. Cross-validate for a stable estimate of the average MSE
    X_all = df.drop(columns=["MEDV"]).to_numpy()
    y_all = df["MEDV"].to_numpy()
    cv_mse = cross_validate_model(_build_model(), X_all, y_all)

    # 6. Report
    print_report(MODEL_NAME, test_mse, cv_mse, metrics)


if __name__ == "__main__":
    main()
