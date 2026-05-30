# MLOps Assignment 1 — Boston Housing Price Prediction

A complete, automated machine-learning workflow that predicts house prices on
the Boston Housing dataset using two classical scikit-learn regressors, built
around a single set of **generic, reusable** pipeline functions.

| Branch | Script | Model |
|--------|--------|-------|
| `dtree` (merged into `main`) | `train.py` | `DecisionTreeRegressor` |
| `kernelridge` | `train2.py` | `KernelRidge` (RBF) |

`train.py` and `train2.py` call the **exact same** functions in `misc.py`
(`load_data`, `preprocess_data`, `train_model`, `evaluate_model`,
`cross_validate_model`); they differ only in the line that creates the model.

## Repository structure

```
.
├── README.md             # this file
├── .gitignore
├── requirements.txt      # pinned runtime dependencies
├── misc.py               # generic reusable functions + config
├── train.py              # DecisionTreeRegressor pipeline
├── train2.py             # KernelRidge pipeline        (kernelridge branch)
├── test_misc.py          # unit tests for the generic functions
└── .github/workflows/ci.yml   # GitHub Actions CI      (kernelridge branch)
```

## 1. Install dependencies

```bash
conda create -n mlops_a1 python=3.11 -y
conda activate mlops_a1
pip install -r requirements.txt
```

## 2. Run the models

```bash
python train.py     # Decision Tree Regressor
python train2.py    # Kernel Ridge Regressor (on the kernelridge branch)
```

Each script prints the model name, the **test-set MSE** (the average MSE), the
**5-fold cross-validated average MSE**, plus RMSE and R² for context.

## 3. Run the tests (optional, also run automatically in CI)

```bash
pip install pytest
pytest -q
```

## 4. Continuous Integration

Every push to the `kernelridge` branch triggers the **ML Models CI** GitHub
Actions workflow: it checks out the code, installs dependencies, runs the unit
tests, then runs `train.py` and `train2.py`, displaying both models'
performance in the Actions logs.

> The dataset is downloaded at runtime from the original CMU source
> (`http://lib.stat.cmu.edu/datasets/boston`); if that is unreachable, the code
> automatically falls back to the same dataset on OpenML, so the pipeline always
> runs.
