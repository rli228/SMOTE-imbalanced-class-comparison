"""Label-noise remediation methods.

Each remediation takes a (potentially noisy) training set (X, y) and returns
a cleaned training set plus the indices of rows it considered suspicious.
The downstream rebalancing strategies (baseline / class_weight / SMOTE /
undersample) then run on top of the cleaned data exactly as before.

Currently implemented:

- ``no_remediation`` — passthrough; returns the input unchanged.
- ``cleanlab_drop`` — Cleanlab's confident-learning routine identifies likely
  mislabeled rows and we **drop** them.
- ``cleanlab_relabel`` — same identification, but we **flip** the suspect
  rows' labels to the model's predicted class instead of dropping.

All Cleanlab-based methods do their own inner cross-validation to obtain
out-of-fold predicted probabilities. That inner CV runs strictly inside the
outer training fold — the outer test fold is never seen during cleaning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from cleanlab.filter import find_label_issues
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict


@dataclass(frozen=True)
class RemediationResult:
    X: np.ndarray
    y: np.ndarray
    suspect_indices: np.ndarray  # indices INTO THE INPUT (X, y), ranked most-suspect-first
    method: str


RemediateFn = Callable[..., RemediationResult]


def no_remediation(X: np.ndarray, y: np.ndarray, **_: object) -> RemediationResult:
    return RemediationResult(X=X, y=y, suspect_indices=np.empty(0, dtype=int), method="none")


def _oof_pred_probs(
    X: np.ndarray,
    y: np.ndarray,
    *,
    cv_n_folds: int,
    random_state: int,
) -> np.ndarray:
    """Out-of-fold predict_proba via stratified inner CV."""
    inner_cv = StratifiedKFold(n_splits=cv_n_folds, shuffle=True, random_state=random_state)
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, random_state=random_state
    )
    return cross_val_predict(clf, X, y, cv=inner_cv, method="predict_proba", n_jobs=1)


def _find_issues(y: np.ndarray, oof_probs: np.ndarray) -> np.ndarray:
    """Return indices ranked by self-confidence (most likely mislabeled first)."""
    return np.asarray(
        find_label_issues(
            labels=y,
            pred_probs=oof_probs,
            return_indices_ranked_by="self_confidence",
            filter_by="prune_by_noise_rate",
        ),
        dtype=int,
    )


def cleanlab_drop(
    X: np.ndarray,
    y: np.ndarray,
    *,
    cv_n_folds: int = 3,
    random_state: int = 42,
) -> RemediationResult:
    """Drop rows Cleanlab thinks are mislabeled."""
    oof = _oof_pred_probs(X, y, cv_n_folds=cv_n_folds, random_state=random_state)
    issues = _find_issues(y, oof)
    keep = np.ones(len(y), dtype=bool)
    keep[issues] = False
    return RemediationResult(
        X=X[keep],
        y=y[keep],
        suspect_indices=issues,  # preserve self-confidence ranking
        method="cleanlab_drop",
    )


def cleanlab_relabel(
    X: np.ndarray,
    y: np.ndarray,
    *,
    cv_n_folds: int = 3,
    random_state: int = 42,
) -> RemediationResult:
    """Flip the labels of rows Cleanlab thinks are mislabeled to the model's predicted class."""
    oof = _oof_pred_probs(X, y, cv_n_folds=cv_n_folds, random_state=random_state)
    issues = _find_issues(y, oof)
    y_new = y.copy()
    if len(issues) > 0:
        y_new[issues] = oof[issues].argmax(axis=1)
    return RemediationResult(
        X=X,
        y=y_new,
        suspect_indices=issues,  # preserve self-confidence ranking
        method="cleanlab_relabel",
    )


REMEDIATIONS: dict[str, RemediateFn] = {
    "none": no_remediation,
    "cleanlab_drop": cleanlab_drop,
    "cleanlab_relabel": cleanlab_relabel,
}


def list_remediations() -> list[str]:
    return list(REMEDIATIONS.keys())


def get_remediation(name: str) -> RemediateFn:
    if name not in REMEDIATIONS:
        raise KeyError(f"Unknown remediation {name!r}. Available: {list_remediations()}")
    return REMEDIATIONS[name]
