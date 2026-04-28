"""Phase 2 — PU-method benchmark (Bagged-PU).

Mirror of phase2_experiment.py but the "method" is a PU classifier rather
than a (rebalancing strategy + HGB) pair. Same noise-injection harness,
same clean-test evaluation, so results are directly comparable to the
Cleanlab Phase 2 numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .data import load_creditcard
from .label_noise import DISTRIBUTIONS, flip
from .pu_methods import BaggedPUClassifier

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase2_pu"
FIG_DIR = RESULTS_DIR / "figures"


@dataclass(frozen=True)
class Phase2PUConfig:
    n_splits: int = 3
    flip_rates: tuple[float, ...] = (0.30, 0.50)
    distributions: tuple[str, ...] = DISTRIBUTIONS
    flip_seeds: tuple[int, ...] = (42,)
    n_bags_list: tuple[int, ...] = (10,)
    outer_random_state: int = 42


def _fit_and_score(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    n_bags: int,
    random_state: int,
) -> tuple[float, float]:
    if len(np.unique(y_tr)) < 2:
        return float("nan"), float("nan")
    clf = BaggedPUClassifier(n_bags=n_bags, random_state=random_state)
    clf.fit(X_tr, y_tr)
    y_score = clf.predict_proba(X_val)[:, 1]
    return float(average_precision_score(y_val, y_score)), float(roc_auc_score(y_val, y_score))


def run(config: Phase2PUConfig | None = None) -> pd.DataFrame:
    config = config or Phase2PUConfig()
    X, y = load_creditcard()
    amount = X["Amount"].to_numpy()
    X_np = X.to_numpy()
    y_np = y.to_numpy()

    skf = StratifiedKFold(n_splits=config.n_splits, shuffle=True, random_state=config.outer_random_state)
    splits = list(skf.split(X_np, y_np))

    rows: list[dict] = []

    print("=== Clean anchor (BaggedPU) ===")
    for n_bags in config.n_bags_list:
        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            pr, roc = _fit_and_score(
                X_np[train_idx], y_np[train_idx], X_np[val_idx], y_np[val_idx],
                n_bags=n_bags, random_state=config.outer_random_state + fold_idx,
            )
            rows.append(dict(
                method="bagged_pu", n_bags=n_bags, distribution="clean", flip_rate=0.0,
                flip_seed=-1, fold=fold_idx, n_flipped=0, pr_auc_clean=pr, roc_auc_clean=roc,
            ))
            print(f"  bagged_pu(n_bags={n_bags}) | CLEAN | fold {fold_idx}: PR-AUC={pr:.4f}")

    print("\n=== Noise sweep (BaggedPU) ===")
    for distribution in config.distributions:
        for flip_rate in config.flip_rates:
            for seed in config.flip_seeds:
                for fold_idx, (train_idx, val_idx) in enumerate(splits):
                    X_tr_orig = X_np[train_idx]
                    y_tr_orig = y_np[train_idx]
                    X_val = X_np[val_idx]
                    y_val_clean = y_np[val_idx]
                    amount_tr = amount[train_idx]

                    fr = flip(
                        distribution=distribution, y=y_tr_orig, flip_rate=flip_rate,
                        random_state=seed + fold_idx, amount=amount_tr,
                    )
                    for n_bags in config.n_bags_list:
                        pr, roc = _fit_and_score(
                            X_tr_orig, fr.y_noisy, X_val, y_val_clean,
                            n_bags=n_bags, random_state=config.outer_random_state + fold_idx,
                        )
                        rows.append(dict(
                            method="bagged_pu", n_bags=n_bags, distribution=distribution,
                            flip_rate=flip_rate, flip_seed=seed, fold=fold_idx,
                            n_flipped=int(len(fr.flipped_idx)),
                            pr_auc_clean=pr, roc_auc_clean=roc,
                        ))
                        print(
                            f"  bagged_pu(n_bags={n_bags:2d}) | {distribution:17s} | r={flip_rate:.3f} | "
                            f"seed {seed} | fold {fold_idx}: PR-AUC={pr:.4f}"
                        )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "per_run.csv", index=False)

    agg = (
        df.groupby(["method", "n_bags", "distribution", "flip_rate"], as_index=False)
        .agg(
            pr_auc_mean=("pr_auc_clean", "mean"),
            pr_auc_std=("pr_auc_clean", "std"),
            roc_auc_mean=("roc_auc_clean", "mean"),
            n_runs=("pr_auc_clean", "count"),
        )
        .sort_values(["n_bags", "distribution", "flip_rate"])
        .reset_index(drop=True)
    )

    # Per-n_bags clean anchor for gap-closed
    clean_per_nbags = (
        agg[agg["distribution"] == "clean"][["n_bags", "pr_auc_mean"]]
        .rename(columns={"pr_auc_mean": "clean_baseline"})
    )
    sweep = agg[agg["distribution"] != "clean"].merge(clean_per_nbags, on="n_bags", how="left")
    sweep["pr_auc_drop"] = sweep["clean_baseline"] - sweep["pr_auc_mean"]

    agg.to_csv(RESULTS_DIR / "aggregated.csv", index=False)
    sweep.to_csv(RESULTS_DIR / "sweep.csv", index=False)

    print("\n=== BaggedPU PR-AUC on clean test fold ===")
    pd.set_option("display.width", 200)
    print(agg.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
