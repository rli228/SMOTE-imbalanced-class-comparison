"""Resampling strategies for imbalanced classification.

Each strategy is a small description object that knows two things:
  1. How (if at all) to transform a training set before fitting.
  2. Any model kwargs it needs (e.g., class_weight='balanced').

The experiment runner applies the transform *inside* a CV fold — never on the
held-out validation data. That's the single biggest methodological pitfall in
this space, so we keep the logic narrow and explicit here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

ResampleFn = Callable[[pd.DataFrame, pd.Series, int], tuple[pd.DataFrame, pd.Series]]


def _identity(X: pd.DataFrame, y: pd.Series, random_state: int) -> tuple[pd.DataFrame, pd.Series]:
    return X, y


def _smote(X: pd.DataFrame, y: pd.Series, random_state: int) -> tuple[pd.DataFrame, pd.Series]:
    sampler = SMOTE(random_state=random_state, k_neighbors=5)
    X_res, y_res = sampler.fit_resample(X, y)
    return X_res, y_res


def _undersample(X: pd.DataFrame, y: pd.Series, random_state: int) -> tuple[pd.DataFrame, pd.Series]:
    sampler = RandomUnderSampler(random_state=random_state)
    X_res, y_res = sampler.fit_resample(X, y)
    return X_res, y_res


@dataclass(frozen=True)
class Strategy:
    name: str
    resample: ResampleFn
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    description: str = ""


STRATEGIES: dict[str, Strategy] = {
    "baseline": Strategy(
        name="baseline",
        resample=_identity,
        description="No rebalancing. Fit on the natural class distribution.",
    ),
    "class_weight": Strategy(
        name="class_weight",
        resample=_identity,
        model_kwargs={"class_weight": "balanced"},
        description="Cost-sensitive learning — scales minority-class loss by inverse frequency.",
    ),
    "smote": Strategy(
        name="smote",
        resample=_smote,
        description="Synthetic Minority Oversampling — generates synthetic minority points by interpolating between k-NN.",
    ),
    "undersample": Strategy(
        name="undersample",
        resample=_undersample,
        description="Random undersampling of the majority class to parity with the minority.",
    ),
}


def list_strategies() -> list[str]:
    return list(STRATEGIES.keys())


def get_strategy(name: str) -> Strategy:
    if name not in STRATEGIES:
        raise KeyError(f"Unknown strategy '{name}'. Available: {list_strategies()}")
    return STRATEGIES[name]
