"""Synthetic-noise benchmark — Phase 1.1 of the label-noise sprint.

Protocol (per `docs/label-noise/evaluation_protocol.md`):

  * Outer stratified K-fold CV.
  * For each (flip_rate, distribution, seed, outer-fold) cell:
      - Take the outer train fold; inject noise into its labels (positives → 0).
      - Leave the outer test fold's labels CLEAN (untouched).
      - For each existing baseline strategy (baseline, class_weight, SMOTE,
        undersample): scale (if needed) on noised train, resample the noised
        train, fit, predict on clean test, score PR-AUC against CLEAN labels.
  * Aggregate across folds and seeds; write metrics + degradation plots.

This first iteration benchmarks the four BASELINE strategies under noise.
Remediation methods (Cleanlab, nnPU, forward-correction) are layered in
subsequent iterations on top of the same harness.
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
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .data import load_creditcard
from .experiment import MODELS, ModelSpec  # reuse the model specs
from .label_noise import DISTRIBUTIONS, flip
from .resampling import Strategy, get_strategy, list_strategies

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "noise"
FIG_DIR = RESULTS_DIR / "figures"


@dataclass(frozen=True)
class NoiseRunConfig:
    n_splits: int = 3
    flip_rates: tuple[float, ...] = (0.01, 0.05, 0.10)
    distributions: tuple[str, ...] = DISTRIBUTIONS
    flip_seeds: tuple[int, ...] = (42,)
    strategies: tuple[str, ...] = tuple(list_strategies())
    models: tuple[str, ...] = ("hgb",)
    outer_random_state: int = 42


def _fit_and_score(
    *,
    spec: ModelSpec,
    strategy: Strategy,
    X_tr: np.ndarray,
    y_tr_noisy: np.ndarray,
    X_val: np.ndarray,
    y_val_clean: np.ndarray,
    random_state: int,
) -> tuple[float, float]:
    """Standard fit with a strategy's in-fold resampling, eval against CLEAN test.

    Returns (pr_auc_on_clean, roc_auc_on_clean).
    """
    if spec.needs_scaling:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_val = scaler.transform(X_val)

    X_tr_df = pd.DataFrame(X_tr)
    y_tr_ser = pd.Series(y_tr_noisy)
    X_tr_res, y_tr_res = strategy.resample(X_tr_df, y_tr_ser, random_state)
    X_tr_res = X_tr_res.to_numpy() if isinstance(X_tr_res, pd.DataFrame) else np.asarray(X_tr_res)
    y_tr_res = y_tr_res.to_numpy() if isinstance(y_tr_res, pd.Series) else np.asarray(y_tr_res)

    # Guard: if the resampler wiped out one class (undersample at flip_rate=1), skip.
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
    pr = float(average_precision_score(y_val_clean, y_score))
    roc = float(roc_auc_score(y_val_clean, y_score))
    return pr, roc


def run(config: NoiseRunConfig | None = None) -> pd.DataFrame:
    config = config or NoiseRunConfig()
    X, y = load_creditcard()
    amount = X["Amount"].to_numpy()
    X_np = X.to_numpy()
    y_np = y.to_numpy()

    skf = StratifiedKFold(
        n_splits=config.n_splits, shuffle=True, random_state=config.outer_random_state
    )
    splits = list(skf.split(X_np, y_np))

    rows: list[dict] = []

    # First: clean-baseline PR-AUC per (model, strategy, fold). Needed as the
    # anchor for gap-closed later (and as a sanity check against main results).
    print("=== Clean-label baseline (anchor) ===")
    for model_name in config.models:
        spec = MODELS[model_name]
        for strategy_name in config.strategies:
            strategy = get_strategy(strategy_name)
            for fold_idx, (train_idx, val_idx) in enumerate(splits):
                X_tr, X_val = X_np[train_idx], X_np[val_idx]
                y_tr, y_val = y_np[train_idx], y_np[val_idx]
                pr, roc = _fit_and_score(
                    spec=spec,
                    strategy=strategy,
                    X_tr=X_tr,
                    y_tr_noisy=y_tr,
                    X_val=X_val,
                    y_val_clean=y_val,
                    random_state=config.outer_random_state + fold_idx,
                )
                rows.append(
                    dict(
                        model=model_name,
                        strategy=strategy_name,
                        distribution="clean",
                        flip_rate=0.0,
                        flip_seed=-1,
                        fold=fold_idx,
                        n_flipped=0,
                        pr_auc_clean=pr,
                        roc_auc_clean=roc,
                    )
                )
                print(
                    f"  {model_name:6s} | {strategy_name:13s} | CLEAN | fold {fold_idx}: "
                    f"PR-AUC={pr:.4f} ROC-AUC={roc:.4f}"
                )

    print("\n=== Noise sweep ===")
    for distribution in config.distributions:
        for flip_rate in config.flip_rates:
            for seed in config.flip_seeds:
                for model_name in config.models:
                    spec = MODELS[model_name]
                    for strategy_name in config.strategies:
                        strategy = get_strategy(strategy_name)
                        for fold_idx, (train_idx, val_idx) in enumerate(splits):
                            X_tr, X_val = X_np[train_idx], X_np[val_idx]
                            y_tr, y_val = y_np[train_idx], y_np[val_idx]
                            amount_tr = amount[train_idx]

                            # Inject noise into the TRAIN FOLD ONLY.
                            result = flip(
                                distribution=distribution,
                                y=y_tr,
                                flip_rate=flip_rate,
                                random_state=seed + fold_idx,
                                amount=amount_tr,
                            )
                            pr, roc = _fit_and_score(
                                spec=spec,
                                strategy=strategy,
                                X_tr=X_tr,
                                y_tr_noisy=result.y_noisy,
                                X_val=X_val,
                                y_val_clean=y_val,  # CLEAN evaluation!
                                random_state=config.outer_random_state + fold_idx,
                            )
                            rows.append(
                                dict(
                                    model=model_name,
                                    strategy=strategy_name,
                                    distribution=distribution,
                                    flip_rate=flip_rate,
                                    flip_seed=seed,
                                    fold=fold_idx,
                                    n_flipped=int(len(result.flipped_idx)),
                                    pr_auc_clean=pr,
                                    roc_auc_clean=roc,
                                )
                            )
                            print(
                                f"  {model_name:6s} | {strategy_name:13s} | "
                                f"{distribution:17s} | r={flip_rate:.3f} | seed {seed} | "
                                f"fold {fold_idx}: PR-AUC={pr:.4f} (flipped {len(result.flipped_idx)})"
                            )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "per_fold_metrics.csv", index=False)

    # Aggregate: mean PR-AUC per (model, strategy, distribution, flip_rate) across folds & seeds.
    agg = (
        df.groupby(["model", "strategy", "distribution", "flip_rate"], as_index=False)
        .agg(
            pr_auc_mean=("pr_auc_clean", "mean"),
            pr_auc_std=("pr_auc_clean", "std"),
            roc_auc_mean=("roc_auc_clean", "mean"),
            n_runs=("pr_auc_clean", "count"),
        )
        .sort_values(["model", "distribution", "strategy", "flip_rate"])
        .reset_index(drop=True)
    )
    agg.to_csv(RESULTS_DIR / "aggregated.csv", index=False)
    print("\n=== Aggregated PR-AUC on clean test fold ===")
    print(agg.to_string(index=False))

    _plot_degradation_curves(agg, config)
    return agg


def _plot_degradation_curves(agg: pd.DataFrame, config: NoiseRunConfig) -> None:
    """One plot per model — each panel is a distribution; lines are strategies."""
    for model_name in config.models:
        sub = agg[agg["model"] == model_name]
        distributions_in_data = [d for d in ["clean", *config.distributions] if d in sub["distribution"].unique()]
        # We want clean as the leftmost "reference" — actually simpler: just plot the noise distributions
        # and annotate the clean-baseline horizontal line.
        noise_dists = [d for d in distributions_in_data if d != "clean"]
        if not noise_dists:
            continue
        fig, axes = plt.subplots(1, len(noise_dists), figsize=(6 * len(noise_dists), 5), sharey=True, squeeze=False)
        axes = axes[0]
        for ax, dist in zip(axes, noise_dists):
            strat_order = list(config.strategies)
            for strategy_name in strat_order:
                s = sub[(sub["strategy"] == strategy_name) & (sub["distribution"] == dist)].sort_values("flip_rate")
                if s.empty:
                    continue
                ax.plot(s["flip_rate"], s["pr_auc_mean"], marker="o", label=strategy_name, linewidth=1.6)
                ax.fill_between(
                    s["flip_rate"],
                    s["pr_auc_mean"] - s["pr_auc_std"].fillna(0),
                    s["pr_auc_mean"] + s["pr_auc_std"].fillna(0),
                    alpha=0.12,
                )
            # Clean baseline horizontal lines per strategy
            for strategy_name in strat_order:
                clean_row = sub[(sub["strategy"] == strategy_name) & (sub["distribution"] == "clean")]
                if not clean_row.empty:
                    ax.axhline(
                        clean_row["pr_auc_mean"].iloc[0],
                        linestyle="--",
                        alpha=0.35,
                        linewidth=0.9,
                    )
            ax.set_xlabel("Flip rate (fraction of positives flipped to negative)")
            ax.set_title(f"{dist} noise")
            ax.grid(True, alpha=0.3)
            ax.set_xticks(sorted(sub[sub["distribution"] != "clean"]["flip_rate"].unique()))
        axes[0].set_ylabel("PR-AUC on clean test fold")
        axes[-1].legend(loc="lower left", fontsize=9)
        fig.suptitle(f"PR-AUC degradation under label noise — {model_name}  (dashed = clean baseline)")
        fig.tight_layout()
        out_path = FIG_DIR / f"degradation_{model_name}.png"
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        print(f"  wrote {out_path}")
