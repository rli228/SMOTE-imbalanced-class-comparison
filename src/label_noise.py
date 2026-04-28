"""Synthetic label-noise injection for PU / noisy-negative experiments.

Two distributions are supported:

- **SCAR** (Selected Completely At Random): every positive has equal probability
  of being flipped. Textbook PU assumption.
- **Biased by inverse Amount**: lower-amount positives are flipped preferentially.
  Proxy for "small-dollar fraud is more likely to slip past investigator queues."

Only positives → negatives are ever flipped. This matches our structural
assumption that positives are trustworthy (ρ_- = 0) and negatives are a mixture
(ρ_+ > 0). Symmetric-noise support can be added later if friendly-fraud
reversal becomes relevant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FlipResult:
    y_noisy: np.ndarray
    flipped_idx: np.ndarray  # indices (into the original y) that were flipped 1→0
    flip_rate_actual: float


def _positive_indices(y: np.ndarray) -> np.ndarray:
    return np.where(y == 1)[0]


def flip_positives_scar(
    y: np.ndarray,
    flip_rate: float,
    random_state: int,
) -> FlipResult:
    """Flip a random fraction of positives to negatives (SCAR)."""
    if not 0.0 <= flip_rate <= 1.0:
        raise ValueError(f"flip_rate must be in [0, 1], got {flip_rate}")

    rng = np.random.default_rng(random_state)
    pos_idx = _positive_indices(y)
    n_to_flip = int(round(flip_rate * len(pos_idx)))
    if n_to_flip == 0:
        return FlipResult(y_noisy=y.copy(), flipped_idx=np.empty(0, dtype=int), flip_rate_actual=0.0)

    flipped = rng.choice(pos_idx, size=n_to_flip, replace=False)
    y_noisy = y.copy()
    y_noisy[flipped] = 0
    return FlipResult(
        y_noisy=y_noisy,
        flipped_idx=np.sort(flipped),
        flip_rate_actual=n_to_flip / len(pos_idx),
    )


def flip_positives_biased_inverse_amount(
    y: np.ndarray,
    amount: np.ndarray,
    flip_rate: float,
    random_state: int,
) -> FlipResult:
    """Flip positives with probability ∝ 1 / (1 + Amount).

    Low-amount positives are flipped more often — proxy for small-dollar fraud
    being disproportionately missed in production.
    """
    if not 0.0 <= flip_rate <= 1.0:
        raise ValueError(f"flip_rate must be in [0, 1], got {flip_rate}")
    if len(amount) != len(y):
        raise ValueError(f"amount length {len(amount)} != y length {len(y)}")

    rng = np.random.default_rng(random_state)
    pos_idx = _positive_indices(y)
    n_to_flip = int(round(flip_rate * len(pos_idx)))
    if n_to_flip == 0:
        return FlipResult(y_noisy=y.copy(), flipped_idx=np.empty(0, dtype=int), flip_rate_actual=0.0)

    weights = 1.0 / (1.0 + np.maximum(amount[pos_idx], 0.0))
    weights = weights / weights.sum()
    flipped = rng.choice(pos_idx, size=n_to_flip, replace=False, p=weights)
    y_noisy = y.copy()
    y_noisy[flipped] = 0
    return FlipResult(
        y_noisy=y_noisy,
        flipped_idx=np.sort(flipped),
        flip_rate_actual=n_to_flip / len(pos_idx),
    )


def flip(
    *,
    distribution: str,
    y: np.ndarray,
    flip_rate: float,
    random_state: int,
    amount: np.ndarray | None = None,
) -> FlipResult:
    """Dispatch flipper. `distribution` is 'scar' or 'biased_invamount'."""
    if distribution == "scar":
        return flip_positives_scar(y, flip_rate, random_state)
    if distribution == "biased_invamount":
        if amount is None:
            raise ValueError("biased_invamount requires `amount` array")
        return flip_positives_biased_inverse_amount(y, amount, flip_rate, random_state)
    raise ValueError(f"Unknown distribution: {distribution!r}")


DISTRIBUTIONS: tuple[str, ...] = ("scar", "biased_invamount")
