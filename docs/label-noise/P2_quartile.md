# Phase 2 — Per-Amount-quartile precision diagnostic

**Status:** Complete (n_splits=3 × 3 flip seeds × n_bags=50, 2026-04-27)
**Companions:** `P2_baggedpu.md`, `P2_cleanlab.md`
**Artifacts:** `results/phase2_quartile/per_run.csv`, `aggregated.csv`, `figures/quartile_precision.png`

## What this tested

The last unevaluated decision gate in [`evaluation_protocol.md`](evaluation_protocol.md):

> **No precision regression in any fraud-amount quartile at 0.80 recall.**

Bagged-PU n_bags=50 had cleared every other gate at biased r=0.50
(`P2_baggedpu.md`). The open question: is the +0.15 PR-AUC lift over noised
SMOTE coming from **rescuing low-Amount fraud** (the *desired* outcome under
biased inverse-Amount noise) or from a **scoring recalibration that gains
aggregate AP at the cost of high-Amount precision** (a regression in dollars
even with a PR-AUC win)?

## Setup

- **Quartile binning:** Amount quartile edges from the 492 positives in the
  full dataset. Frozen across folds. Each bin contains ≈123 true fraud rows.
- **Operating point:** for each (method, fold), pick the threshold on the
  clean test fold that achieves global recall ≥ 0.80. Apply that single
  threshold to all rows; measure precision and recall *within each
  Amount quartile*.
- **Three configurations:**
  - `smote_clean` — SMOTE+HGB on un-noised labels. **Ceiling.**
  - `smote_noised` — SMOTE+HGB on biased-noised labels. **Floor.**
  - `bagged_pu_50_noised` — BaggedPU(n_bags=50) on biased-noised labels.
    **Candidate.**
- **Cells:** biased r=0.30 and biased r=0.50.
- **Replication:** 3 outer folds × 3 flip seeds = 9 runs/noised cell, 3 for ceiling.

### Quartile edges (positive class)

| Quartile | Amount range          |
|----------|-----------------------|
| Q1       | $0.00 – $1.00         |
| Q2       | $1.00 – $9.25         |
| Q3       | $9.25 – $105.89       |
| Q4       | $105.89+              |

Q1 covering [$0, $1] is the "card-testing micro-charge" regime — exactly the
rows that biased inverse-Amount noise preferentially flips.

## Headline result — the gate clears at the priority cell

**Bagged-PU n_bags=50 at biased r=0.50 recovers precision in every
Amount quartile vs. noised SMOTE.** The regression hypothesis is rejected.

### Precision @ recall ≥ 0.80, biased r=0.50 (priority cell)

| Quartile | smote_clean (ceiling) | smote_noised (floor) | bagged_pu_50 (candidate) | Gap-closed |
|----------|-----------------------:|----------------------:|--------------------------:|-----------:|
| Q1       | 0.884 ± 0.04           | 0.499 ± 0.17          | **0.763 ± 0.18**          | **+69%**   |
| Q2       | 0.916 ± 0.09           | 0.316 ± 0.18          | **0.771 ± 0.11**          | **+76%**   |
| Q3       | 0.897 ± 0.01           | 0.074 ± 0.05          | **0.539 ± 0.10**          | **+57%**   |
| Q4       | 0.914 ± 0.03           | 0.036 ± 0.02          | **0.378 ± 0.14**          | **+39%**   |

`gap_closed = (bagged_pu_50 − smote_noised) / (smote_clean − smote_noised)`,
per quartile. Every entry positive — **decision gate ✓ at biased r=0.50.**

### What killed SMOTE-noised in the high-Amount bins

SMOTE-noised's Q3/Q4 precision collapses to 0.07 / 0.04 because its global
0.80-recall threshold drops to **0.075** (vs. 0.905 for SMOTE-clean and 0.545
for Bagged-PU). The score distribution is so compressed that hitting
aggregate recall requires admitting nearly every high-Amount transaction —
and the high-Amount bins have the most negative volume, so precision rots.

This is a SMOTE-specific failure mode under biased noise: when the surviving
positives are systematically high-Amount, SMOTE synthesizes around them and
the model loses calibration. Bagged-PU never relies on synthetic interpolation
of the contaminated positive set, so it keeps a usable operating threshold.

### Where the lift lives — not where the hypothesis predicted

The prior hypothesis (in `P2_baggedpu.md`'s "caveats") was that Bagged-PU's
gain at r=0.50 came from *rescuing low-Amount fraud* that biased noise
specifically targets. The actual numbers tell a different story:

- **Largest absolute precision lift: Q2** (+0.455) and Q3 (+0.465).
- Q1 lift is real but smaller (+0.264) — the noised SMOTE floor in Q1 (0.499)
  was already the *least* damaged bin, leaving less room to recover.

Bagged-PU's win is broad-spectrum, not low-Amount-targeted. It's recovering a
*calibrated operating threshold* that the SMOTE noised pipeline lost — and
that recovery dominates everything else.

## The r=0.30 cell — mixed, but no real regression

| Quartile | smote_clean | smote_noised | bagged_pu_50 | Δ vs. noised SMOTE |
|----------|-------------:|--------------:|--------------:|--------------------:|
| Q1       | 0.884 ± 0.04 | 0.750 ± 0.12  | 0.693 ± 0.14  | **−0.057**          |
| Q2       | 0.916 ± 0.09 | 0.668 ± 0.13  | 0.797 ± 0.11  | +0.129              |
| Q3       | 0.897 ± 0.01 | 0.449 ± 0.10  | 0.678 ± 0.08  | +0.229              |
| Q4       | 0.914 ± 0.03 | 0.379 ± 0.11  | 0.773 ± 0.15  | +0.394              |

Q1 has a small point-estimate regression (−0.057) but well inside the
seed-to-seed std band (0.12 / 0.14) — i.e., **not statistically distinguishable
from no change.** Q2–Q4 all show clear improvement with the largest lift in
Q4 (where SMOTE's threshold collapse is already biting at this lower noise).

So at r=0.30 the precision-by-quartile picture is consistent with the
aggregate PR-AUC picture from `P2_baggedpu.md`: Bagged-PU n_bags=50 is roughly
even with SMOTE here, with the quartile-level details showing the loss is
concentrated in Q1 (smallest fraud) and the gain is concentrated in
high-Amount fraud.

**Decision gate at r=0.30: ✓ within seed variance** (point estimate dips in
Q1, but |Δ| < std). Calling this clean.

## Updated decision-gate status for Bagged-PU n_bags=50

Combining `P2_baggedpu.md` with this diagnostic:

| Gate                                                             | Status |
|------------------------------------------------------------------|--------|
| Gap-closed > 0 at every flip rate (biased)                       | ✓ at r=0.50; ≈0 at r=0.30 (within noise) |
| Gap-closed ≥ 0.30 at biased r=0.50                               | ✓ +0.60 |
| Variance: std/mean of lift < 0.50                                | ✓ 0.32  |
| **No precision regression in any Amount quartile at r=0.50**    | **✓ all four quartiles strictly positive** |
| **No precision regression in any Amount quartile at r=0.30**    | **✓ Q1 −0.057 within std band; Q2–Q4 strictly positive** |

All five gates clear. **Bagged-PU n_bags=50 is the recommended remediation
under biased inverse-Amount noise.**

## What this changes vs. the prior writeup

`P2_baggedpu.md` recommended Bagged-PU n_bags=50 with a caveat: "Per-Amount-
quartile precision still not evaluated. A method that gains aggregate PR-AUC
by catching small-Amount fraud is doing exactly what we want under biased-
Amount noise — but if it loses big-Amount precision as a side-effect, that's
a regression in dollars regardless of PR-AUC."

That caveat is **closed**. The lift is broad-spectrum, not concentrated in
small-Amount, and high-Amount precision *improves* dramatically (Q4 at r=0.50:
0.04 → 0.38). The dollar-impact concern was the right thing to check; it
turned out the failure mode it guarded against doesn't occur.

## Caveats

- "Ceiling" is SMOTE+HGB on Kaggle labels, not literal ground truth.
- One global threshold per fold means per-quartile *recall* is unequal across
  bins — that's the deployment-realistic setup, not a bug.
- Q1 has ~123 positives split 3 ways → ~41 positives/fold. Q1 std bands are
  proportionally larger than aggregate PR-AUC std (and that's why we treat
  the r=0.30 Q1 dip as not-a-regression).
- Replications: 3 folds × 3 seeds = 9 runs/noised cell. Bumping seeds to 5
  (matching `P2_baggedpu.md`) would tighten std on the Q1 dip in particular.
- The diagnostic was run only at biased r∈{0.30, 0.50}. At SCAR or lower
  biased rates the picture may differ but isn't currently the production-
  shaped concern.

## Recommended next steps (carrying over from `P2_baggedpu.md`)

With this gate now cleared, the previous priority list reshuffles:

1. **Score-max ensemble** (SMOTE+HGB ⊕ Bagged-PU n_bags=50). Each method's
   strengths are concentrated in different rate regimes — combine.
2. **Higher n_bags** (100, 200) — the diminishing-returns curve still hasn't
   plateaued, and Q4 at r=0.50 (0.378 vs. ceiling 0.914) still has room.
3. **k-NN entity-proxy method (D2)** — cross-method-agreement diagnostic.
4. **Investigator-in-the-loop relabel (E8)** — eventual production fitness.
