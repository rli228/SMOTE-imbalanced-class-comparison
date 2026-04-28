"""Phase 2 — per-Amount-quartile precision diagnostic.

Closes the one decision gate (Priya stop condition #4 / evaluation_protocol.md
"no precision regression in any fraud-amount quartile") that the prior Phase 2
work didn't directly evaluate.

For the priority noise cell(s) we compare three configurations head-to-head and
report precision and recall *within each Amount quartile* at the global
0.80-recall threshold:

  * `smote_clean`  — SMOTE+HGB on un-noised train (the ceiling).
  * `smote_noised` — SMOTE+HGB on noised train (the floor we're recovering from).
  * `bagged_pu_50_noised` — BaggedPU(n_bags=50) on noised train (the candidate).

Hypothesis being tested: BaggedPU's PR-AUC lift at biased r=0.50 comes from
recovering low-Amount fraud that biased-noise specifically targets. If true,
the Q1 bin should show the largest precision recovery and high-Amount bins
(Q3, Q4) should not regress vs. SMOTE clean. If false — i.e., we trade
high-Amount precision for low-Amount precision — that's a regression in dollar
terms even with a PR-AUC win, and the gate fails.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from .data import load_creditcard
from .evaluate import amount_quartile_edges, precision_recall_by_amount_quartile
from .label_noise import flip
from .pu_methods import BaggedPUClassifier
from .resampling import get_strategy

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase2_quartile"
FIG_DIR = RESULTS_DIR / "figures"


@dataclass(frozen=True)
class Phase2QuartileConfig:
    n_splits: int = 3
    flip_rates: tuple[float, ...] = (0.30, 0.50)
    distributions: tuple[str, ...] = ("biased_invamount",)
    flip_seeds: tuple[int, ...] = (42, 43, 44)
    n_bags: int = 50
    target_recall: float = 0.80
    outer_random_state: int = 42


def _smote_predict_scores(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, *, random_state: int,
) -> np.ndarray:
    strategy = get_strategy("smote")
    X_tr_df = pd.DataFrame(X_tr)
    y_tr_ser = pd.Series(y_tr)
    X_tr_res, y_tr_res = strategy.resample(X_tr_df, y_tr_ser, random_state)
    X_tr_res = X_tr_res.to_numpy()
    y_tr_res = y_tr_res.to_numpy()
    if len(np.unique(y_tr_res)) < 2:
        return np.full(len(X_val), np.nan)
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, random_state=random_state,
    )
    model.fit(X_tr_res, y_tr_res)
    return model.predict_proba(X_val)[:, 1]


def _bagged_pu_predict_scores(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, *, n_bags: int, random_state: int,
) -> np.ndarray:
    if len(np.unique(y_tr)) < 2:
        return np.full(len(X_val), np.nan)
    clf = BaggedPUClassifier(n_bags=n_bags, random_state=random_state)
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_val)[:, 1]


def _record(
    rows: list[dict],
    *,
    method: str,
    distribution: str,
    flip_rate: float,
    flip_seed: int,
    fold: int,
    y_true: np.ndarray,
    y_score: np.ndarray,
    amount_val: np.ndarray,
    quartile_edges: np.ndarray,
    target_recall: float,
) -> None:
    pr_auc = float(average_precision_score(y_true, y_score))
    quartile_result = precision_recall_by_amount_quartile(
        y_true=y_true, y_score=y_score, amount=amount_val,
        quartile_edges=quartile_edges, target_recall=target_recall,
    )
    base = dict(
        method=method,
        distribution=distribution,
        flip_rate=flip_rate,
        flip_seed=flip_seed,
        fold=fold,
        pr_auc=pr_auc,
        threshold=quartile_result["threshold"],
        global_precision=quartile_result["global_precision"],
        global_recall=quartile_result["global_recall"],
    )
    for q in quartile_result["quartiles"]:
        rows.append(dict(
            **base,
            quartile=q["quartile"],
            edge_lo=q["edge_lo"],
            edge_hi=q["edge_hi"],
            n_pos=q["n_pos"],
            n_neg=q["n_neg"],
            tp=q["tp"], fp=q["fp"], fn=q["fn"],
            precision=q["precision"],
            recall=q["recall"],
        ))


def run(config: Phase2QuartileConfig | None = None) -> pd.DataFrame:
    config = config or Phase2QuartileConfig()
    X, y = load_creditcard()
    amount = X["Amount"].to_numpy()
    X_np = X.to_numpy()
    y_np = y.to_numpy()

    quartile_edges = amount_quartile_edges(amount[y_np == 1])
    print(
        f"Amount quartile edges (from {(y_np == 1).sum()} positives): "
        f"{[round(e, 2) for e in quartile_edges]}"
    )

    skf = StratifiedKFold(n_splits=config.n_splits, shuffle=True, random_state=config.outer_random_state)
    splits = list(skf.split(X_np, y_np))

    rows: list[dict] = []

    print("\n=== smote_clean (ceiling) ===")
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        rs = config.outer_random_state + fold_idx
        y_score = _smote_predict_scores(
            X_np[train_idx], y_np[train_idx], X_np[val_idx], random_state=rs,
        )
        _record(
            rows, method="smote_clean", distribution="clean",
            flip_rate=0.0, flip_seed=-1, fold=fold_idx,
            y_true=y_np[val_idx], y_score=y_score, amount_val=amount[val_idx],
            quartile_edges=quartile_edges, target_recall=config.target_recall,
        )
        last = rows[-1]
        print(
            f"  fold {fold_idx}: PR-AUC={last['pr_auc']:.4f}  thr={last['threshold']:.4f}  "
            f"P_global={last['global_precision']:.3f}  R_global={last['global_recall']:.3f}"
        )

    print("\n=== Noised cells: smote_noised + bagged_pu_50_noised ===")
    for distribution in config.distributions:
        for flip_rate in config.flip_rates:
            for seed in config.flip_seeds:
                for fold_idx, (train_idx, val_idx) in enumerate(splits):
                    X_tr = X_np[train_idx]
                    y_tr_clean = y_np[train_idx]
                    X_val = X_np[val_idx]
                    y_val = y_np[val_idx]
                    amount_val = amount[val_idx]
                    amount_tr = amount[train_idx]
                    rs = config.outer_random_state + fold_idx

                    fr = flip(
                        distribution=distribution, y=y_tr_clean, flip_rate=flip_rate,
                        random_state=seed + fold_idx, amount=amount_tr,
                    )

                    y_score_smote = _smote_predict_scores(
                        X_tr, fr.y_noisy, X_val, random_state=rs,
                    )
                    _record(
                        rows, method="smote_noised", distribution=distribution,
                        flip_rate=flip_rate, flip_seed=seed, fold=fold_idx,
                        y_true=y_val, y_score=y_score_smote, amount_val=amount_val,
                        quartile_edges=quartile_edges, target_recall=config.target_recall,
                    )

                    y_score_pu = _bagged_pu_predict_scores(
                        X_tr, fr.y_noisy, X_val, n_bags=config.n_bags, random_state=rs,
                    )
                    _record(
                        rows, method="bagged_pu_50_noised", distribution=distribution,
                        flip_rate=flip_rate, flip_seed=seed, fold=fold_idx,
                        y_true=y_val, y_score=y_score_pu, amount_val=amount_val,
                        quartile_edges=quartile_edges, target_recall=config.target_recall,
                    )

                    pr_smote = rows[-2 * 4]["pr_auc"]  # first quartile row of the smote_noised block
                    pr_pu = rows[-1 * 4]["pr_auc"]
                    print(
                        f"  {distribution:17s} | r={flip_rate:.3f} | seed {seed} | fold {fold_idx}:"
                        f" smote PR-AUC={pr_smote:.4f}  bagged_pu_50 PR-AUC={pr_pu:.4f}"
                    )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "per_run.csv", index=False)

    agg = (
        df.groupby(["method", "distribution", "flip_rate", "quartile"], as_index=False)
        .agg(
            edge_lo=("edge_lo", "first"),
            edge_hi=("edge_hi", "first"),
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            global_precision_mean=("global_precision", "mean"),
            global_recall_mean=("global_recall", "mean"),
            n_pos_mean=("n_pos", "mean"),
            n_runs=("precision", "count"),
        )
        .sort_values(["distribution", "flip_rate", "method", "quartile"])
        .reset_index(drop=True)
    )
    agg.to_csv(RESULTS_DIR / "aggregated.csv", index=False)

    print("\n=== Per-Amount-quartile precision (mean over folds × seeds) ===")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", None)
    print(agg.to_string(index=False))

    _plot_quartile_precision(agg, config)
    return df


def _plot_quartile_precision(agg: pd.DataFrame, config: Phase2QuartileConfig) -> None:
    """Grouped bar chart: per-quartile precision, one panel per (distribution, flip_rate)."""
    methods_in_order = ["smote_clean", "smote_noised", "bagged_pu_50_noised"]
    method_colors = {
        "smote_clean": "#2c7fb8",
        "smote_noised": "#fdae61",
        "bagged_pu_50_noised": "#1a9850",
    }

    cells: list[tuple[str, float]] = []
    for distribution in config.distributions:
        for flip_rate in config.flip_rates:
            cells.append((distribution, flip_rate))

    # smote_clean lives under distribution="clean"; we overlay it on every panel.
    clean_rows = agg[agg["method"] == "smote_clean"].sort_values("quartile")

    fig, axes = plt.subplots(
        1, len(cells),
        figsize=(5.2 * len(cells), 4.4),
        sharey=True,
        squeeze=False,
    )
    axes = axes[0]
    for ax, (distribution, flip_rate) in zip(axes, cells):
        sub = agg[(agg["distribution"] == distribution) & (agg["flip_rate"] == flip_rate)]
        if sub.empty:
            ax.set_axis_off()
            continue
        quartiles = sorted(sub["quartile"].unique())
        xs = np.arange(len(quartiles))
        width = 0.8 / len(methods_in_order)

        for i, method in enumerate(methods_in_order):
            if method == "smote_clean":
                m = clean_rows.set_index("quartile").reindex(quartiles)
            else:
                m = sub[sub["method"] == method].set_index("quartile").reindex(quartiles)
            heights = m["precision_mean"].values
            errs = m["precision_std"].values
            ax.bar(
                xs + i * width, heights, width=width,
                yerr=errs, capsize=3,
                color=method_colors[method], label=method,
            )
        ax.set_xticks(xs + width)
        ax.set_xticklabels([f"Q{q + 1}" for q in quartiles])
        ax.set_xlabel("Amount quartile (positives)")
        ax.set_title(f"{distribution} r={flip_rate:.2f}")
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylim(0.0, 1.02)
    axes[0].set_ylabel(f"Precision @ recall ≥ {config.target_recall:.2f}")
    axes[-1].legend(loc="lower right", fontsize=9)
    fig.suptitle("Per-Amount-quartile precision: ceiling vs. floor vs. Bagged-PU")
    fig.tight_layout()
    out_path = FIG_DIR / "quartile_precision.png"
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    run()
