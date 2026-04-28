"""Load the Credit Card Fraud dataset from OpenML.

OpenML hosts the canonical Kaggle credit-card-fraud dataset publicly (no auth).
We cache the parsed DataFrame as a local parquet/csv so subsequent runs are fast.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_PATH = DATA_DIR / "creditcard.csv.gz"

# OpenML dataset: "CreditCardFraudDetection" (id 1597 hosts the 284k-row version)
OPENML_NAME = "CreditCardFraudDetection"
OPENML_VERSION = 1


def load_creditcard(force_refresh: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) for the Credit Card Fraud dataset.

    Features are the 28 PCA components V1..V28 plus Time and Amount.
    Target y is 0 (legitimate) / 1 (fraud).
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if CACHE_PATH.exists() and not force_refresh:
        df = pd.read_csv(CACHE_PATH)
    else:
        bundle = fetch_openml(
            name=OPENML_NAME,
            version=OPENML_VERSION,
            as_frame=True,
            parser="auto",
        )
        df = bundle.frame.copy()
        # OpenML sometimes returns the target as string/category
        target_col = bundle.target.name
        df[target_col] = df[target_col].astype(int)
        df = df.rename(columns={target_col: "Class"})
        df.to_csv(CACHE_PATH, index=False, compression="gzip")

    y = df["Class"].astype(int)
    X = df.drop(columns=["Class"])
    # Enforce numeric dtype — a few OpenML columns arrive as object
    X = X.apply(pd.to_numeric, errors="coerce").astype(np.float64)
    return X, y


def describe(X: pd.DataFrame, y: pd.Series) -> dict:
    n_pos = int(y.sum())
    n = len(y)
    return {
        "n_rows": n,
        "n_features": X.shape[1],
        "n_positive": n_pos,
        "n_negative": n - n_pos,
        "positive_rate": n_pos / n,
    }


if __name__ == "__main__":
    X, y = load_creditcard()
    print(describe(X, y))
