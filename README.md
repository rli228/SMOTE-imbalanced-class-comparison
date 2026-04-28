# SMOTE vs. Class Weighting vs. Undersampling: a controlled comparison on credit-card fraud

A small, honest comparison of three common approaches to class imbalance, run on
the public Credit Card Fraud Detection dataset (Dal Pozzolo et al., 2015; ~284k
transactions, 0.17% positive rate).

**TL;DR** — this repo is not a research contribution. It's "here's what happens
when you actually run these side-by-side under a disciplined protocol." See the
[Results](#results) section for the punchline and the [Discussion](#discussion)
for the tradeoffs that tend to matter in practice.

## Why this repo exists

Most writeups on class imbalance fall into one of two failure modes:

1. They apply SMOTE (or any resampling) to the *whole* dataset before the
   train/validation split, which leaks synthetic minority information into
   validation and makes every method look better than it is.
2. They report ROC-AUC on a dataset with 0.17% positive rate, which flatters
   every model because ROC-AUC is dominated by majority-class ranking.

This repo avoids both: resampling is applied **inside each CV fold's training
split only**, and the headline metric is **PR-AUC (average precision)**, with
precision/recall reported at a fixed operating point (recall = 0.80, the kind
of constraint an anti-fraud team actually cares about).

## Dataset

- **Source:** Credit Card Fraud Detection, via OpenML (`CreditCardFraudDetection`, v1).
  Fetched automatically on first run — no Kaggle API key needed.
- **Rows:** 284,807
- **Features:** `V1..V28` (PCA components of anonymized originals), `Time`, `Amount`.
- **Target:** `Class` — 0 (legitimate) / 1 (fraud). Positive rate ≈ 0.172%.

## Methods compared

| Strategy         | What it does                                                                                   |
|------------------|------------------------------------------------------------------------------------------------|
| `baseline`       | Fit on the natural class distribution — no rebalancing.                                        |
| `class_weight`   | Cost-sensitive learning — the minority class's loss is scaled by inverse frequency.            |
| `smote`          | Synthetic Minority Oversampling — generate synthetic minority points by interpolating k-NN.    |
| `undersample`    | Random undersampling of the majority class down to parity with the minority.                   |

Models: **Logistic Regression** (scaled features) and **HistGradientBoosting**
(unscaled, sklearn's gradient-boosted trees — stdlib dep only). Two learners so
the story isn't an artifact of one.

## Methodology

- **Stratified 5-fold cross-validation** on the full 284k dataset.
- **Scaling and resampling both fit on the training fold only**, then applied
  (or not) to the held-out validation fold. This is the part almost every
  blog post gets wrong.
- **Threshold selection:** per-fold, the decision threshold is picked as the
  highest threshold whose recall on the validation fold ≥ 0.80. We then report
  precision at that threshold. This isolates "how well does this method rank?"
  (PR-AUC) from "how cheap is a given recall target?" (precision at the operating point).
- **Random seed:** 42, with per-fold seed offsets so resamplers are deterministic.

### The pitfall this repo refuses to step in

```
# WRONG — inflates every method's score
X_res, y_res = SMOTE().fit_resample(X, y)
X_tr, X_val, y_tr, y_val = train_test_split(X_res, y_res, ...)

# RIGHT — resample only the training fold
X_tr, X_val, y_tr, y_val = train_test_split(X, y, stratify=y, ...)
X_tr_res, y_tr_res = SMOTE().fit_resample(X_tr, y_tr)
```

The first pattern puts synthetic neighbors of validation-set fraud cases *into*
the training set. The resulting PR-AUC can be 0.1–0.3 points higher than honest
scoring would give you.

## Results

Metrics are means across 5 stratified folds. `P@0.8R` is precision at the
threshold that achieves ≥0.80 recall on each fold.

<!-- RESULTS_TABLE_START -->

### HistGradientBoosting

| Strategy     | PR-AUC        | ROC-AUC       | P@0.8R | F1@0.8R | FP (sum over folds) |
|--------------|---------------|---------------|--------|---------|---------------------|
| **smote**    | **0.842 ± 0.021** | 0.979 ± 0.010 | **0.884** | **0.841** | 58 |
| class_weight | 0.740 ± 0.041 | 0.963 ± 0.003 | 0.732 | 0.757 | 183 |
| undersample  | 0.712 ± 0.032 | 0.982 ± 0.009 | 0.576 | 0.668 | 310 |
| baseline     | 0.682 ± 0.066 | 0.872 ± 0.040 | 0.207 | 0.237 | 54,718 |

### Logistic Regression

| Strategy       | PR-AUC        | ROC-AUC       | P@0.8R | F1@0.8R | FP (sum over folds) |
|----------------|---------------|---------------|--------|---------|---------------------|
| **baseline**   | **0.758 ± 0.023** | 0.974 ± 0.008 | 0.724 | **0.762** | 156 |
| class_weight   | 0.730 ± 0.028 | 0.979 ± 0.009 | **0.728** | 0.760 | 168 |
| smote          | 0.729 ± 0.033 | 0.978 ± 0.009 | 0.705 | 0.738 | 233 |
| undersample    | 0.664 ± 0.061 | 0.978 ± 0.008 | 0.501 | 0.599 | 520 |

<!-- RESULTS_TABLE_END -->

Full tables in `results/metrics.csv` and `results/per_fold_metrics.csv`.

### PR curves (last held-out fold)

![PR curves — HistGradientBoosting](results/figures/pr_curves_hgb.png)

![PR curves — Logistic Regression](results/figures/pr_curves_logreg.png)

## Discussion

Four things jumped out, some of them against my prior.

### 1. ROC-AUC lies here — except when it doesn't

For seven of the eight (model × strategy) combos, ROC-AUC sits between 0.96
and 0.98 — a 2-point band that hides a **17-point PR-AUC spread** (0.66 →
0.84). That's the textbook warning about ROC under heavy imbalance.

The one exception is telling: **HGB baseline drops to ROC-AUC 0.87**. When
a method is so bad at the minority class that even ROC-AUC notices, that's a
signal the model has essentially failed to learn the fraud boundary at all —
not just a calibration issue. More on that below.

### 2. SMOTE is the big winner on HGB (+0.16 PR-AUC vs. baseline)

SMOTE + HistGradientBoosting reached **PR-AUC 0.842** — a meaningful margin
over class weighting (0.740) and a dominant margin over no rebalancing
(0.682). The F1@0.8R gap is even starker: 0.84 vs. 0.24, because a
precision-0.88 classifier at 80% recall is actually shippable, while a
precision-0.21 one buries ops in false positives.

Why does SMOTE help HGB so much when it barely moves logreg? HGB with 300
boosting rounds can carve arbitrarily complex regions around the minority;
synthetic neighbors give it the density it needs to commit to those regions
instead of keeping minority leaves tiny and conservative. Logreg, bound to a
single hyperplane, can't exploit the extra density — and the synthetic points
near the class boundary just blur its decision surface.

### 3. Baseline logistic regression quietly wins its bracket

This surprised me. On logreg, **no rebalancing beat class weighting, SMOTE,
and undersampling** on PR-AUC:

    baseline        0.758
    class_weight    0.730
    smote           0.729
    undersample     0.664

The ranking is still preserved — logreg learns a decent boundary from the
natural distribution, and rebalancing mostly perturbs the probabilities
upward without making the ranking sharper. This is a useful reminder: if your
model can already rank well, rebalancing often just changes *where the
threshold lands*, not *how good the ranking is*. You can get the same effect
by moving the threshold after the fact.

### 4. Random undersampling consistently loses

On both models, undersampling was the worst method: PR-AUC 0.66 (logreg) and
0.71 (HGB). This is what "throwing away 99.8% of your data" buys you. Its
only defensible use is compute — training on 800 rows is fast. The quality
loss isn't subtle.

### A small caveat

The HGB baseline's extremely low P@0.8R (0.21) is partly a threshold-picker
artifact. When a model barely separates classes, the 0.80-recall threshold
lands near the noise floor of its probabilities (~0.001), and precision
collapses. Interpret HGB baseline as "fundamentally did not learn the task,"
not "learned fine but calibrated weirdly." PR-AUC confirms that reading.

### What the FP column tells you

The rightmost column — false positives summed across all 5 folds — is the
production cost column. To catch ~80% of fraud (397/492 true positives),
SMOTE-on-HGB raises **58** false alarms in total. Baseline HGB raises
**54,718**. That's the real swing: the bottom of the table isn't an
academic-metric loss, it's an alert-fatigue catastrophe.

### Bottom line

- If you only have time for one thing, **try SMOTE with a gradient-boosted
  tree model and PR-AUC as your metric**.
- If SMOTE doesn't help (it often won't for linear models), don't assume
  rebalancing has failed — check whether your model is ranking well and just
  needs a better threshold.
- Always report the operating point you care about (precision at target
  recall, or vice versa). Reporting ROC-AUC alone on 0.17% imbalance tells
  you almost nothing about shippability.

## Reproducing

```bash
pip install -r requirements.txt
python -m scripts.run_experiment
```

First run downloads the dataset via OpenML (~150 MB, cached to `data/creditcard.csv.gz`).
Subsequent runs are data-free. Full run is ~5–10 min on a laptop CPU.

Options:

```bash
python -m scripts.run_experiment --n-splits 5 --target-recall 0.80 --random-state 42
```

Outputs land in `results/`:

- `metrics.csv` — aggregated per (model, strategy)
- `per_fold_metrics.csv` — raw per-fold numbers
- `figures/pr_curves_{model}.png` — PR curves for each model, strategies overlaid

## Layout

```
src/
  data.py         # OpenML loader with local gzipped-CSV cache
  resampling.py   # 4 strategies behind a uniform interface
  evaluate.py     # PR-AUC / ROC-AUC / threshold picker / PR plot
  experiment.py   # stratified K-fold runner — the methodology lives here
scripts/
  run_experiment.py
results/
  metrics.csv
  per_fold_metrics.csv
  figures/
```

## References

- Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). *Calibrating probability with undersampling for unbalanced classification.* IEEE SSCI.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR.
- `imbalanced-learn` — https://imbalanced-learn.org/
