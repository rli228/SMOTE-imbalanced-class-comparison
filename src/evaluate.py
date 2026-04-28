"""Evaluation metrics and plotting for imbalanced binary classification.

Primary metric: PR-AUC (average precision). Under heavy imbalance, ROC-AUC can
look impressive while PR-AUC reveals how the model actually performs at
production-relevant operating points.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless — we're saving PNGs, not showing windows

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


@dataclass
class FoldMetrics:
    strategy: str
    model: str
    fold: int
    pr_auc: float
    roc_auc: float
    precision_at_thr: float
    recall_at_thr: float
    f1_at_thr: float
    threshold: float
    tn: int
    fp: int
    fn: int
    tp: int

    def to_dict(self) -> dict:
        return asdict(self)


def pick_threshold_for_recall(y_true: np.ndarray, y_score: np.ndarray, target_recall: float = 0.80) -> float:
    """Lowest-precision-cost threshold that achieves at least `target_recall`.

    In fraud, recall is the usually the business-side constraint ("catch 80% of
    fraud") — so we fix recall and report the precision it buys you.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # precision_recall_curve returns arrays of length n_thresholds + 1;
    # thresholds[i] separates precision[i+1]/recall[i+1] from the previous point.
    # Find the highest threshold whose recall >= target.
    eligible = np.where(recall[:-1] >= target_recall)[0]
    if eligible.size == 0:
        return float(thresholds[0])
    # recall is monotonic non-increasing as threshold rises; pick the highest threshold still meeting target
    idx = eligible[-1]
    return float(thresholds[idx])


def score_fold(
    *,
    strategy: str,
    model: str,
    fold: int,
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_recall: float = 0.80,
) -> FoldMetrics:
    pr_auc = float(average_precision_score(y_true, y_score))
    roc_auc = float(roc_auc_score(y_true, y_score))
    threshold = pick_threshold_for_recall(y_true, y_score, target_recall)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return FoldMetrics(
        strategy=strategy,
        model=model,
        fold=fold,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        precision_at_thr=float(precision_score(y_true, y_pred, zero_division=0)),
        recall_at_thr=float(recall_score(y_true, y_pred, zero_division=0)),
        f1_at_thr=float(f1_score(y_true, y_pred, zero_division=0)),
        threshold=threshold,
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def precision_at_k_recovery(
    *,
    suspect_scores: np.ndarray,
    candidate_indices: np.ndarray,
    flipped_indices: np.ndarray,
    k: int | None = None,
) -> float:
    """Precision@K on the label-recovery task.

    Given per-row "this looks mislabeled" scores (higher = more suspicious)
    restricted to the candidate set (e.g., all currently-labeled-0 rows),
    what fraction of the top-K suspects are actually rows we flipped?

    Args:
        suspect_scores: shape [len(candidate_indices)] — suspicion score per candidate
        candidate_indices: indices (into the full dataset) of the rows being scored
        flipped_indices: indices of rows we know are genuinely mislabeled (ground truth)
        k: cutoff. Defaults to len(flipped_indices) — the "oracle budget" case.
    """
    if len(suspect_scores) != len(candidate_indices):
        raise ValueError("suspect_scores and candidate_indices must align in length")
    if k is None:
        k = len(flipped_indices)
    if k <= 0:
        return 0.0
    order = np.argsort(-suspect_scores)  # descending
    top_k_candidates = candidate_indices[order[:k]]
    flipped_set = set(flipped_indices.tolist())
    hits = sum(1 for idx in top_k_candidates if int(idx) in flipped_set)
    return hits / k


def amount_quartile_edges(amount_positives: np.ndarray) -> np.ndarray:
    """Quartile edges of Amount among true positives.

    Returned as a length-5 array `[0, Q1, Q2, Q3, +inf)` so it can be used
    directly with `np.digitize`. Computing edges from the positive class means
    each bin contains roughly equal numbers of true fraud — the unit Devon's
    "fraud-amount quartile" framing was reasoning about.
    """
    if amount_positives.size == 0:
        raise ValueError("Need at least one positive to compute Amount quartiles")
    q1, q2, q3 = np.quantile(amount_positives, [0.25, 0.50, 0.75])
    return np.array([0.0, float(q1), float(q2), float(q3), float("inf")])


def precision_recall_by_amount_quartile(
    *,
    y_true: np.ndarray,
    y_score: np.ndarray,
    amount: np.ndarray,
    quartile_edges: np.ndarray,
    target_recall: float = 0.80,
) -> dict:
    """Per-quartile precision and recall at the global target-recall threshold.

    Picks one threshold on the full test fold to achieve `target_recall` overall,
    then evaluates precision and recall *within each Amount quartile* at that
    same threshold. This matches the deployment setup (one global decision rule)
    and is what Priya's stop condition #4 asks for.

    Returns a dict with `threshold`, `global_precision`, `global_recall`, and a
    list of per-quartile dicts under `quartiles`, each with bin index, edges,
    n_pos / n_neg in the bin, and precision / recall at the global threshold.
    """
    threshold = pick_threshold_for_recall(y_true, y_score, target_recall)
    y_pred = (y_score >= threshold).astype(int)

    bins = np.digitize(amount, quartile_edges[1:-1], right=False)  # 0..3

    quartiles: list[dict] = []
    for q in range(len(quartile_edges) - 1):
        mask = bins == q
        n_pos = int(((y_true == 1) & mask).sum())
        n_neg = int(((y_true == 0) & mask).sum())
        tp = int(((y_pred == 1) & (y_true == 1) & mask).sum())
        fp = int(((y_pred == 1) & (y_true == 0) & mask).sum())
        fn = int(((y_pred == 0) & (y_true == 1) & mask).sum())
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
        quartiles.append(dict(
            quartile=q,
            edge_lo=float(quartile_edges[q]),
            edge_hi=float(quartile_edges[q + 1]),
            n_pos=n_pos,
            n_neg=n_neg,
            tp=tp, fp=fp, fn=fn,
            precision=precision,
            recall=recall,
        ))

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return dict(
        threshold=float(threshold),
        global_precision=float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan"),
        global_recall=float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan"),
        quartiles=quartiles,
    )


def gap_closed(
    *,
    clean_baseline: float,
    noised_baseline: float,
    noised_remediated: float,
) -> float:
    """Fraction of the clean-vs-noised performance gap that a remediation closes.

    gap_closed = (noised_remediated - noised_baseline) / (clean_baseline - noised_baseline)

    1.0 = fully recovered clean baseline. 0.0 = no-op. Negative = hurt.
    Returns NaN if the denominator is ~0 (no gap to close).
    """
    denom = clean_baseline - noised_baseline
    if abs(denom) < 1e-9:
        return float("nan")
    return (noised_remediated - noised_baseline) / denom


def plot_pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    *,
    title: str,
    out_path: Path,
) -> None:
    """Overlay PR curves for multiple strategies.

    curves: {label: (precision_array, recall_array, pr_auc)}
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for label, (precision, recall, pr_auc) in curves.items():
        ax.plot(recall, precision, label=f"{label} (PR-AUC={pr_auc:.3f})", linewidth=1.6)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
