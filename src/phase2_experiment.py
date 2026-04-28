"""Phase 2 — remediation-method benchmark.

Builds on Phase 1.1's harness but adds a *remediation* dimension. For each
(distribution, flip_rate, seed, outer-fold) cell:

  1. Inject noise into the outer train fold.
  2. For each remediation method (none / cleanlab_drop / cleanlab_relabel):
       - apply the remediation to the noised training data;
       - for each rebalancing strategy: scale + resample + fit + score on the
         CLEAN outer test fold.

Tracks both extrinsic (PR-AUC on clean test) and intrinsic (Precision@K
against the known flipped indices) metrics. Computes gap-closed against the
clean-anchor baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .data import load_creditcard
from .experiment import MODELS, ModelSpec
from .label_noise import DISTRIBUTIONS, flip
from .remediation import REMEDIATIONS, RemediationResult, get_remediation
from .resampling import Strategy, get_strategy, list_strategies

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "phase2"
FIG_DIR = RESULTS_DIR / "figures"


@dataclass(frozen=True)
class Phase2Config:
    n_splits: int = 3
    flip_rates: tuple[float, ...] = (0.10, 0.30, 0.50)
    distributions: tuple[str, ...] = DISTRIBUTIONS
    flip_seeds: tuple[int, ...] = (42, 43)
    strategies: tuple[str, ...] = tuple(list_strategies())
    models: tuple[str, ...] = ("hgb",)
    remediations: tuple[str, ...] = ("none", "cleanlab_drop", "cleanlab_relabel")
    cleanlab_inner_folds: int = 3
    outer_random_state: int = 42


def _fit_and_score_clean_eval(
    *,
    spec: ModelSpec,
    strategy: Strategy,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    random_state: int,
) -> tuple[float, float]:
    """Fit with the strategy's resampling, score on a clean validation set."""
    if spec.needs_scaling:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_val = scaler.transform(X_val)

    X_tr_df = pd.DataFrame(X_tr)
    y_tr_ser = pd.Series(y_tr)
    X_tr_res, y_tr_res = strategy.resample(X_tr_df, y_tr_ser, random_state)
    X_tr_res = X_tr_res.to_numpy() if isinstance(X_tr_res, pd.DataFrame) else np.asarray(X_tr_res)
    y_tr_res = y_tr_res.to_numpy() if isinstance(y_tr_res, pd.Series) else np.asarray(y_tr_res)

    if len(np.unique(y_tr_res)) < 2:
        return float("nan"), float("nan")

    model = spec.build(strategy, random_state=random_state)
    fit_kwargs = {}
    if (
        "class_weight" in strategy.model_kwargs
        and spec.supports_sample_weight
        and not spec.supports_class_weight
    ):
        fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y_tr_res)
    model.fit(X_tr_res, y_tr_res, **fit_kwargs)
    y_score = model.predict_proba(X_val)[:, 1]
    return float(average_precision_score(y_val, y_score)), float(roc_auc_score(y_val, y_score))


def _precision_at_k(suspect_indices_ranked: np.ndarray, flipped_indices: np.ndarray, k: int) -> float:
    if k <= 0 or len(suspect_indices_ranked) == 0:
        return float("nan")
    flipped_set = set(int(i) for i in flipped_indices)
    top_k = suspect_indices_ranked[:k]
    hits = sum(1 for i in top_k if int(i) in flipped_set)
    return hits / k


def run(config: Phase2Config | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = config or Phase2Config()
    X, y = load_creditcard()
    amount = X["Amount"].to_numpy()
    X_np = X.to_numpy()
    y_np = y.to_numpy()

    skf = StratifiedKFold(n_splits=config.n_splits, shuffle=True, random_state=config.outer_random_state)
    splits = list(skf.split(X_np, y_np))

    rows: list[dict] = []

    # 1) Clean-label anchor (no noise, no remediation) — gives clean_baseline per (model, strategy)
    print("=== Clean anchor ===")
    for model_name in config.models:
        spec = MODELS[model_name]
        for strategy_name in config.strategies:
            strategy = get_strategy(strategy_name)
            for fold_idx, (train_idx, val_idx) in enumerate(splits):
                pr, roc = _fit_and_score_clean_eval(
                    spec=spec,
                    strategy=strategy,
                    X_tr=X_np[train_idx],
                    y_tr=y_np[train_idx],
                    X_val=X_np[val_idx],
                    y_val=y_np[val_idx],
                    random_state=config.outer_random_state + fold_idx,
                )
                rows.append(
                    dict(
                        model=model_name,
                        strategy=strategy_name,
                        remediation="none",
                        distribution="clean",
                        flip_rate=0.0,
                        flip_seed=-1,
                        fold=fold_idx,
                        n_flipped=0,
                        n_suspects=0,
                        precision_at_k=float("nan"),
                        pr_auc_clean=pr,
                        roc_auc_clean=roc,
                    )
                )
                print(f"  {model_name:6s} | {strategy_name:13s} | CLEAN | fold {fold_idx}: PR-AUC={pr:.4f}")

    # 2) Noise + remediation sweep
    print("\n=== Noise + remediation sweep ===")
    for distribution in config.distributions:
        for flip_rate in config.flip_rates:
            for seed in config.flip_seeds:
                for fold_idx, (train_idx, val_idx) in enumerate(splits):
                    X_tr_orig = X_np[train_idx]
                    y_tr_orig = y_np[train_idx]
                    X_val = X_np[val_idx]
                    y_val_clean = y_np[val_idx]
                    amount_tr = amount[train_idx]

                    flip_result = flip(
                        distribution=distribution,
                        y=y_tr_orig,
                        flip_rate=flip_rate,
                        random_state=seed + fold_idx,
                        amount=amount_tr,
                    )
                    flipped_set = flip_result.flipped_idx
                    n_flipped = len(flipped_set)

                    for remediation_name in config.remediations:
                        rem_fn = get_remediation(remediation_name)
                        if remediation_name == "none":
                            rem: RemediationResult = rem_fn(X_tr_orig, flip_result.y_noisy)
                        else:
                            rem = rem_fn(
                                X_tr_orig,
                                flip_result.y_noisy,
                                cv_n_folds=config.cleanlab_inner_folds,
                                random_state=config.outer_random_state + fold_idx,
                            )
                        n_suspects = int(len(rem.suspect_indices))
                        # Intrinsic metric: Precision@K with K = n_flipped
                        precision_at_k = _precision_at_k(rem.suspect_indices, flipped_set, k=n_flipped)

                        for model_name in config.models:
                            spec = MODELS[model_name]
                            for strategy_name in config.strategies:
                                strategy = get_strategy(strategy_name)
                                pr, roc = _fit_and_score_clean_eval(
                                    spec=spec,
                                    strategy=strategy,
                                    X_tr=rem.X,
                                    y_tr=rem.y,
                                    X_val=X_val,
                                    y_val=y_val_clean,
                                    random_state=config.outer_random_state + fold_idx,
                                )
                                rows.append(
                                    dict(
                                        model=model_name,
                                        strategy=strategy_name,
                                        remediation=remediation_name,
                                        distribution=distribution,
                                        flip_rate=flip_rate,
                                        flip_seed=seed,
                                        fold=fold_idx,
                                        n_flipped=n_flipped,
                                        n_suspects=n_suspects,
                                        precision_at_k=precision_at_k,
                                        pr_auc_clean=pr,
                                        roc_auc_clean=roc,
                                    )
                                )
                        print(
                            f"  {distribution:17s} | r={flip_rate:.3f} | seed {seed} | fold {fold_idx} | "
                            f"{remediation_name:18s}: n_susp={n_suspects:4d} P@K={precision_at_k:.3f} "
                            f"(PR-AUC summary deferred to aggregation)"
                        )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "per_run.csv", index=False)

    # 3) Aggregate to (model, strategy, remediation, distribution, flip_rate)
    agg = (
        df.groupby(
            ["model", "strategy", "remediation", "distribution", "flip_rate"],
            as_index=False,
        )
        .agg(
            pr_auc_mean=("pr_auc_clean", "mean"),
            pr_auc_std=("pr_auc_clean", "std"),
            precision_at_k_mean=("precision_at_k", "mean"),
            precision_at_k_std=("precision_at_k", "std"),
            n_suspects_mean=("n_suspects", "mean"),
            n_runs=("pr_auc_clean", "count"),
        )
        .sort_values(["model", "strategy", "distribution", "flip_rate", "remediation"])
        .reset_index(drop=True)
    )

    # 4) Compute gap-closed for each (model, strategy, distribution, flip_rate, remediation)
    #    using the matching clean-anchor row and the matching "none" remediation row.
    clean_anchor = (
        agg[agg["distribution"] == "clean"][["model", "strategy", "pr_auc_mean"]]
        .rename(columns={"pr_auc_mean": "clean_baseline"})
    )
    noised_baseline = (
        agg[(agg["distribution"] != "clean") & (agg["remediation"] == "none")][
            ["model", "strategy", "distribution", "flip_rate", "pr_auc_mean"]
        ].rename(columns={"pr_auc_mean": "noised_baseline"})
    )
    merged = (
        agg[agg["distribution"] != "clean"]
        .merge(clean_anchor, on=["model", "strategy"], how="left")
        .merge(noised_baseline, on=["model", "strategy", "distribution", "flip_rate"], how="left")
    )
    denom = merged["clean_baseline"] - merged["noised_baseline"]
    merged["gap_closed"] = np.where(
        denom.abs() < 1e-9,
        np.nan,
        (merged["pr_auc_mean"] - merged["noised_baseline"]) / denom,
    )

    summary_cols = [
        "model",
        "strategy",
        "distribution",
        "flip_rate",
        "remediation",
        "pr_auc_mean",
        "pr_auc_std",
        "noised_baseline",
        "clean_baseline",
        "gap_closed",
        "precision_at_k_mean",
        "n_suspects_mean",
        "n_runs",
    ]
    summary = merged[summary_cols].sort_values(
        ["model", "strategy", "distribution", "flip_rate", "remediation"]
    )
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    agg.to_csv(RESULTS_DIR / "aggregated.csv", index=False)
    print("\n=== Gap-closed summary ===")
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))

    _plot_gap_closed(summary, config)
    return summary, df


def _plot_gap_closed(summary: pd.DataFrame, config: Phase2Config) -> None:
    """For each (model, distribution): one panel per strategy; bars for each remediation grouped by flip_rate."""
    for model_name in config.models:
        for distribution in config.distributions:
            sub = summary[(summary["model"] == model_name) & (summary["distribution"] == distribution)]
            if sub.empty:
                continue
            strategies_in_data = list(config.strategies)
            fig, axes = plt.subplots(
                1, len(strategies_in_data),
                figsize=(4 * len(strategies_in_data), 4.2),
                sharey=True,
                squeeze=False,
            )
            axes = axes[0]
            for ax, strat in zip(axes, strategies_in_data):
                s = sub[sub["strategy"] == strat]
                if s.empty:
                    ax.set_axis_off()
                    continue
                rates = sorted(s["flip_rate"].unique())
                rems = [r for r in config.remediations if r != "none"]
                width = 0.8 / max(len(rems), 1)
                xs = np.arange(len(rates))
                for i, rem in enumerate(rems):
                    rs = s[s["remediation"] == rem].set_index("flip_rate").reindex(rates)
                    ax.bar(xs + i * width, rs["gap_closed"].values, width=width, label=rem)
                ax.axhline(0, color="black", linewidth=0.8)
                ax.axhline(0.30, linestyle="--", color="gray", linewidth=0.7)
                ax.set_xticks(xs + (len(rems) - 1) * width / 2)
                ax.set_xticklabels([f"{r:.2f}" for r in rates])
                ax.set_title(strat)
                ax.set_xlabel("flip rate")
                ax.grid(True, axis="y", alpha=0.3)
            axes[0].set_ylabel("gap-closed")
            axes[-1].legend(loc="upper right", fontsize=9)
            fig.suptitle(f"Phase 2 — gap-closed by remediation × strategy ({distribution} noise, {model_name})")
            fig.tight_layout()
            out_path = FIG_DIR / f"gap_closed_{model_name}_{distribution}.png"
            fig.savefig(out_path, dpi=140)
            plt.close(fig)
            print(f"  wrote {out_path}")
