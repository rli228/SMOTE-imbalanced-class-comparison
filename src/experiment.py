"""Run the SMOTE vs. class-weight vs. undersampling comparison.

Design:
  * Stratified K-fold on the full dataset.
  * For each (fold, strategy, model) combo:
      - scale features on the training fold only (fit on train, apply to val)
      - apply the resampling strategy to the *training* fold only
      - fit the model with any strategy-specific kwargs
      - score on the untouched validation fold
  * Aggregate per-fold metrics to mean + std across folds.

The resampling-inside-the-fold discipline is the whole point of this repo's
methodology. Applying SMOTE before the split would leak synthetic minority
information into validation and inflate every metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .data import load_creditcard, describe
from .evaluate import FoldMetrics, plot_pr_curves, score_fold
from .resampling import Strategy, get_strategy, list_strategies

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS_DIR / "figures"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    needs_scaling: bool
    supports_class_weight: bool
    supports_sample_weight: bool

    def build(self, strategy: Strategy, random_state: int):
        if self.name == "logreg":
            kwargs = dict(max_iter=2000, solver="lbfgs", n_jobs=None, random_state=random_state)
            if self.supports_class_weight and "class_weight" in strategy.model_kwargs:
                kwargs["class_weight"] = strategy.model_kwargs["class_weight"]
            return LogisticRegression(**kwargs)
        if self.name == "hgb":
            # HistGradientBoosting doesn't accept class_weight directly; we pass
            # sample_weight at fit time when the strategy asks for balanced weighting.
            return HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.05,
                max_depth=None,
                random_state=random_state,
            )
        raise ValueError(f"Unknown model {self.name!r}")


MODELS: dict[str, ModelSpec] = {
    "logreg": ModelSpec(
        name="logreg",
        needs_scaling=True,
        supports_class_weight=True,
        supports_sample_weight=False,
    ),
    "hgb": ModelSpec(
        name="hgb",
        needs_scaling=False,
        supports_class_weight=False,
        supports_sample_weight=True,
    ),
}


def run(
    *,
    n_splits: int = 5,
    target_recall: float = 0.80,
    random_state: int = 42,
    strategies: list[str] | None = None,
    models: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    X, y = load_creditcard()
    meta = describe(X, y)
    print(f"Dataset: {meta}")

    strategies = strategies or list_strategies()
    models = models or list(MODELS.keys())

    X_np = X.to_numpy()
    y_np = y.to_numpy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # We also accumulate PR curves from the last fold per (strategy, model) for plotting.
    from sklearn.metrics import average_precision_score, precision_recall_curve  # local import to keep top clean

    per_fold_rows: list[dict] = []
    last_fold_curves: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float]] = {}

    for model_name in models:
        spec = MODELS[model_name]
        for strategy_name in strategies:
            strategy = get_strategy(strategy_name)
            # Skip combos that don't make sense:
            # class_weight requires a model that supports weighting
            if strategy_name == "class_weight" and not (spec.supports_class_weight or spec.supports_sample_weight):
                print(f"  skip {model_name} x {strategy_name} (model does not support weighting)")
                continue

            for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_np, y_np)):
                X_tr, X_val = X_np[train_idx], X_np[val_idx]
                y_tr, y_val = y_np[train_idx], y_np[val_idx]

                # 1. Scale if the model needs it — fit on TRAIN only.
                if spec.needs_scaling:
                    scaler = StandardScaler()
                    X_tr = scaler.fit_transform(X_tr)
                    X_val = scaler.transform(X_val)

                # 2. Resample on the training fold only.
                X_tr_df = pd.DataFrame(X_tr)
                y_tr_ser = pd.Series(y_tr)
                X_tr_res, y_tr_res = strategy.resample(X_tr_df, y_tr_ser, random_state + fold_idx)
                X_tr_res = X_tr_res.to_numpy() if isinstance(X_tr_res, pd.DataFrame) else np.asarray(X_tr_res)
                y_tr_res = y_tr_res.to_numpy() if isinstance(y_tr_res, pd.Series) else np.asarray(y_tr_res)

                # 3. Build model and fit.
                model = spec.build(strategy, random_state=random_state + fold_idx)
                fit_kwargs = {}
                if strategy_name == "class_weight" and spec.supports_sample_weight and not spec.supports_class_weight:
                    sw = compute_sample_weight(class_weight="balanced", y=y_tr_res)
                    fit_kwargs["sample_weight"] = sw
                model.fit(X_tr_res, y_tr_res, **fit_kwargs)

                # 4. Score on untouched validation fold.
                y_score = model.predict_proba(X_val)[:, 1]
                m = score_fold(
                    strategy=strategy_name,
                    model=model_name,
                    fold=fold_idx,
                    y_true=y_val,
                    y_score=y_score,
                    target_recall=target_recall,
                )
                per_fold_rows.append(m.to_dict())
                print(
                    f"  {model_name:6s} | {strategy_name:13s} | fold {fold_idx}: "
                    f"PR-AUC={m.pr_auc:.4f}  ROC-AUC={m.roc_auc:.4f}  "
                    f"P@r={m.precision_at_thr:.3f}  R@r={m.recall_at_thr:.3f}  thr={m.threshold:.4f}"
                )

                # Save the last-fold PR curve for plotting.
                if fold_idx == n_splits - 1:
                    precision, recall, _ = precision_recall_curve(y_val, y_score)
                    pr_auc = average_precision_score(y_val, y_score)
                    last_fold_curves[(model_name, strategy_name)] = (precision, recall, float(pr_auc))

    per_fold_df = pd.DataFrame(per_fold_rows)
    agg = (
        per_fold_df.groupby(["model", "strategy"], as_index=False)
        .agg(
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            precision_at_r_mean=("precision_at_thr", "mean"),
            recall_at_r_mean=("recall_at_thr", "mean"),
            f1_at_r_mean=("f1_at_thr", "mean"),
            tp_sum=("tp", "sum"),
            fp_sum=("fp", "sum"),
            fn_sum=("fn", "sum"),
            tn_sum=("tn", "sum"),
        )
        .sort_values(["model", "pr_auc_mean"], ascending=[True, False])
        .reset_index(drop=True)
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    per_fold_df.to_csv(RESULTS_DIR / "per_fold_metrics.csv", index=False)
    agg.to_csv(RESULTS_DIR / "metrics.csv", index=False)

    # PR curves — one plot per model, overlaying strategies.
    for model_name in models:
        curves = {
            strategy: last_fold_curves[(model_name, strategy)]
            for (m, strategy) in last_fold_curves
            if m == model_name
        }
        if curves:
            plot_pr_curves(
                curves,
                title=f"PR curves — {model_name} (held-out fold)",
                out_path=FIG_DIR / f"pr_curves_{model_name}.png",
            )

    return agg, meta
