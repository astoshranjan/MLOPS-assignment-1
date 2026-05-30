"""
make_data.py
================================================================================
One-off utility: fetch the Boston Housing dataset and save it as boston.csv.

This is run once locally to create the committed dataset file so that the CI
pipeline (and any future run) is fully reproducible and does NOT depend on a
live download. It tries several mirrors, in order, and retries until one works:
  1. A stable GitHub-hosted CSV mirror (most reliable)
  2. The original CMU StatLib source (the assignment's method)
  3. OpenML
================================================================================
"""

import io
import time
import urllib.request

import pandas as pd

from misc import FEATURE_NAMES, TARGET, _assemble_from_raw

GITHUB_CSV = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
CMU_URL = "http://lib.stat.cmu.edu/datasets/boston"
EXPECTED_COLS = FEATURE_NAMES + [TARGET]


def _fetch(url: str, timeout: int = 30) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8")


def from_github() -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(_fetch(GITHUB_CSV)))
    df.columns = [c.strip().upper() for c in df.columns]   # crim->CRIM, medv->MEDV, ...
    return df.reindex(columns=EXPECTED_COLS)


def from_cmu() -> pd.DataFrame:
    raw = pd.read_csv(io.StringIO(_fetch(CMU_URL)), sep=r"\s+", skiprows=22, header=None)
    return _assemble_from_raw(raw)


def from_openml() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(name="boston", version=1, as_frame=True)
    X = bunch.data.apply(pd.to_numeric, errors="coerce").reindex(columns=FEATURE_NAMES)
    X[TARGET] = pd.to_numeric(bunch.target, errors="coerce").to_numpy()
    return X


def is_good(df: pd.DataFrame) -> bool:
    return (
        list(df.columns) == EXPECTED_COLS
        and len(df) == 506
        and int(df.isna().sum().sum()) == 0
    )


def main() -> None:
    sources = [("GitHub mirror", from_github), ("CMU", from_cmu), ("OpenML", from_openml)]
    for attempt in range(1, 6):
        for name, fn in sources:
            try:
                df = fn()
                if is_good(df):
                    df.to_csv("boston.csv", index=False)
                    print(f"SUCCESS: saved boston.csv from {name}  (shape {df.shape})")
                    return
                print(f"  {name}: data did not validate, trying next source")
            except Exception as exc:  # noqa: BLE001
                print(f"  {name} failed: {exc}")
        print(f"Attempt {attempt} exhausted; retrying all sources in 5s...\n")
        time.sleep(5)
    print("ERROR: all sources failed. Wait a few minutes and run this again.")


if __name__ == "__main__":
    main()
