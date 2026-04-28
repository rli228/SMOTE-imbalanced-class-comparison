# Evaluation protocol for label-noise experiments

This document locks down *how* we evaluate every method in Phase 1 and Phase 2
of `PLAN.md`, so that no experiment can silently move the goalposts.

## Why a synthetic-noise harness is the right referee

We do not have clean labels on real data (that's the whole point — undetected
fraud contaminates the negatives). But we have two useful facts:

1. **The confirmed positives are trustworthy.** In the Kaggle dataset, a
   label of 1 came from a chargeback or investigator review.
2. **We can manufacture ground-truth-clean vs. ground-truth-noisy pairs.**
   Take the existing labels as our best approximation of clean, then flip a
   known subset of positives to negatives. Now we know which negatives are
   *actually* fraud we tried to hide.

This lets us measure, under controlled conditions, **which noise-remediation
methods degrade gracefully** and **which recover the clean-label
performance** when trained on contaminated data. What it cannot prove is
absolute production performance — that requires hand-relabeled data (E8).

## Two things we measure (not one)

### Intrinsic — label recovery

**Question:** Can the method directly find the rows we flipped?

**Metric:** Precision@K, where K is the number of flipped positives. If we
flipped 100 positives and the method ranks suspect negatives by noise score,
Precision@100 = (flipped rows in the top-100 suspect list) / 100.

Also report the AUPRC of (score vs. flipped-indicator) over all negatives —
this is threshold-independent.

**Who this is fair to:** Cleanlab-style methods that output per-row "noisy
label probability." nnPU and forward-correction don't directly produce
noise-scores, so intrinsic metrics do not apply to them.

### Extrinsic — downstream model quality

**Question:** Does the remediation recover clean-label model performance when
trained on noised data?

**Protocol:** outer stratified K-fold CV. Per fold:
- Test fold labels stay **clean** (untouched).
- Train fold labels get noise injected.
- Fit model with remediation on noised train fold.
- Predict on clean test fold.

**Primary metric:** PR-AUC on the clean test fold.

**Derived metric — "gap closed":**
```
gap_closed = (noised_remediation_PRAUC - noised_baseline_PRAUC)
           / (clean_baseline_PRAUC    - noised_baseline_PRAUC)
```
A value of 1.0 means the remediation fully recovered the clean-label baseline
from the noised one. 0.0 means it did nothing. Negative means it made things
worse. This is the number that decides whether a method ships.

**Who this is fair to:** all methods (cleaners, PU losses, reweighters),
because it measures the end-to-end effect on test-time predictions, not
internal cleaner accuracy.

## Noise-injection distributions

We run every experiment under both:

### SCAR (Selected Completely At Random)

Each positive has equal probability of being flipped, independent of
features. This is the textbook PU-learning assumption.

```
flipped = sample(positives, size=int(flip_rate × n_positive), replace=False)
```

### Biased (inverse-Amount)

Lower-amount positives are more likely to be flipped. Intuition: small-dollar
fraud is less likely to trip investigator review thresholds and is
systematically missed in production.

```
weights = 1 / (1 + Amount[positives])
weights /= weights.sum()
flipped = sample(positives, size=int(flip_rate × n_positive),
                 replace=False, p=weights)
```

**Why both:** a method that recovers well under SCAR but collapses under
biased noise is not a production-ready method — biased noise is the actual
production condition. Reporting both forces that weakness into the open.

A future iteration can add a second biased distribution (weight by
`1 − model_prob` from a clean-labeled baseline run) to test "hard-case"
noise — adversarially correlated with model uncertainty, even meaner than
inverse-Amount.

## Noise-rate sweep

Run at flip rates of **0.5%, 1%, 2%, 5%, 10%**. We expect:

- Methods should converge to clean-baseline performance as flip_rate → 0.
- At flip_rate = 10%, even good methods should show measurable degradation
  on the noisy baseline; a remediation proves its worth by closing > 50%
  of the gap.
- If a method looks identical to baseline across all flip rates, it is a
  no-op and should be dropped.

## Variance: multiple seeds per cell

Random flipping is stochastic — one injection is one data point. Run ≥ 3
independent flip seeds per (flip_rate, distribution) cell and report
mean ± std. A remediation whose gain is smaller than the seed-to-seed std is
not a real gain.

## Folding discipline (carried over from baseline work)

- Outer stratified K-fold (K = 5 for reported experiments; K = 3 allowed for
  development iterations).
- Scaling and resampling fit on **train fold only**.
- Noise injection applies to **train fold only**; test fold keeps original labels.
- If a method requires its own inner CV (Cleanlab needs out-of-fold
  `predict_proba`; nnPU needs a held-out tuning set for $\hat{\pi}$), that
  inner CV runs **inside the train fold**, never peeking at the outer test fold.

## What each experiment reports

A results row for any (method, flip_rate, distribution, seed, fold) must log:

| Column | Meaning |
|---|---|
| `method` | e.g., "cleanlab_drop", "nnpu", "baseline" |
| `flip_rate` | 0.005, 0.01, 0.02, 0.05, 0.10 |
| `distribution` | "scar" or "biased_invamount" |
| `seed` | flip-random-state |
| `fold` | outer CV fold index |
| `pr_auc_clean` | PR-AUC on the clean test fold |
| `pr_auc_noisy_obs` | PR-AUC against the NOISY train-fold labels held out as a second test (not our main metric — included for calibration) |
| `precision_at_k` | intrinsic metric, if applicable — else NaN |
| `gap_closed` | only computed when paired with the same-cell noised-baseline row |
| `n_flipped` | number of positives flipped in this train fold |
| `threshold` | threshold used for precision/recall operating point (chosen on clean test) |

Aggregated view: mean ± std across folds and seeds, pivoted to (method,
flip_rate, distribution).

## Decision gates (tied to PLAN.md § Decision gates)

A remediation method ships iff:

- Gap-closed > 0 at every flip_rate tested (no net harm).
- Gap-closed ≥ 0.30 at flip_rate = 5% under both SCAR and biased noise.
- Gap-closed std across seeds < 0.5 × gap_closed mean (real signal, not
  variance artifact).
- Paired 5×2 CV delta on clean-PR-AUC > +0.015, p < 0.01.
- No precision regression in any fraud-amount quartile at 0.80 recall.

All five must be satisfied. If any fail, the method is documented but not
promoted to Phase 3 synthesis.

## Caveats (Priya's watch-list)

- "Clean" here is "Kaggle's labels." These are not literally clean in
  production. This protocol calibrates methodology, not absolute performance.
- Results under SCAR do not transfer to production, which is structurally
  non-SCAR. Biased-noise results are closer but still synthetic.
- The only way to measure absolute production quality is hand-relabeling
  (PLAN.md, E8). This protocol buys us the right to argue methodologically
  before we spend ops time.
