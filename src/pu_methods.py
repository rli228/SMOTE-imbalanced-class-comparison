"""Positive-Unlabeled learning methods compatible with our HGB backbone.

We can't directly run Kiryo et al. 2017's non-negative PU loss (nnPU) because
HistGradientBoosting is not a differentiable model and doesn't accept arbitrary
loss functions. Instead we implement **Bagged PU** (Mordelet & Vert 2014), a
PU method that wraps any classifier:

  1. Take all rows with the trusted positive label as the "P" set.
  2. For each of `n_bags` bags, sample (without replacement) `n_positive` rows
     from the unlabeled (label-0) pool to act as the "N" set in that bag.
  3. Fit a fresh classifier on (P ∪ N_bag).
  4. At inference, average `predict_proba` across bags.

Mechanism is distinct from Cleanlab's confident-learning: instead of identifying
suspected mislabeled rows, Bagged PU embraces the contamination by repeatedly
sub-sampling the unlabeled pool and ensembling. Hidden positives in the
unlabeled pool become "label noise" in each bag, but the ensemble averages it
out across bags.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass
class BaggedPUClassifier(BaseEstimator, ClassifierMixin):
    n_bags: int = 10
    random_state: int = 42
    base_max_iter: int = 300
    base_learning_rate: float = 0.05

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggedPUClassifier":
        X = np.asarray(X)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        pos_idx = np.where(y == 1)[0]
        unl_idx = np.where(y == 0)[0]
        if len(pos_idx) == 0 or len(unl_idx) == 0:
            raise ValueError("BaggedPU requires both labeled positives and unlabeled rows")

        bag_size = min(len(pos_idx), len(unl_idx))
        self.models_: list[HistGradientBoostingClassifier] = []
        for bag in range(self.n_bags):
            sampled_unl = rng.choice(unl_idx, size=bag_size, replace=False)
            idx = np.concatenate([pos_idx, sampled_unl])
            X_bag = X[idx]
            y_bag = y[idx]
            clf = HistGradientBoostingClassifier(
                max_iter=self.base_max_iter,
                learning_rate=self.base_learning_rate,
                random_state=int(self.random_state + bag),
            )
            clf.fit(X_bag, y_bag)
            self.models_.append(clf)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not getattr(self, "models_", None):
            raise RuntimeError("BaggedPUClassifier is not fitted")
        probs = np.stack([m.predict_proba(X) for m in self.models_], axis=0)
        return probs.mean(axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
