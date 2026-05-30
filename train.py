"""
train.py
================================================================================
Trains and evaluates a DecisionTreeRegressor on the Boston Housing dataset.

Each operation (load -> preprocess -> train -> test -> cross-validate -> report)
is performed by an explicit call to a generic function in misc.py. train2.py is
identical except for the single line that creates the estimator, which proves
the pipeline is fully model-agnostic and reusable.
================================================================================
"""

from sklearn.tree import DecisionTreeRegressor

from misc import (
    compute_metrics,
    cross_validate_model,
    evaluate_model,
    load_data,
    preprocess_data,
    print_report,
    train_model,
)

MODEL_NAME = "DecisionTreeRegressor"


def main() -> None:
    # 1. Load the data
    df = load_data()

    # 2. Preprocess (split + scale)
    X_train, X_test, y_train, y_test = preprocess_data(df)

    # 3. Train
    model = DecisionTreeRegressor(random_state=42)
    model = train_model(model, X_train, y_train)

    # 4. Test / evaluate on the held-out set
    test_mse = evaluate_model(model, X_test, y_test)
    metrics = compute_metrics(y_test, model.predict(X_test))

    # 5. Cross-validate for a stable estimate of the average MSE
    X_all = df.drop(columns=["MEDV"]).to_numpy()
    y_all = df["MEDV"].to_numpy()
    cv_mse = cross_validate_model(DecisionTreeRegressor(random_state=42), X_all, y_all)

    # 6. Report
    print_report(MODEL_NAME, test_mse, cv_mse, metrics)


if __name__ == "__main__":
    main()
