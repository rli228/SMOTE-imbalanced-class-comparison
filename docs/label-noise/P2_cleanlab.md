# Phase 2 — Cleanlab remediation results (first iteration)

**Config:** HistGradientBoosting × 4 strategies × 3 remediations (`none`, `cleanlab_drop`, `cleanlab_relabel`) × 3-fold CV × {SCAR, biased inverse-Amount} × flip rates {0.30, 0.50} × 1 seed (3 runs per cell).

**Artifacts:**
`results/phase2/per_run.csv`, `results/phase2/aggregated.csv`, `results/phase2/summary.csv`,
`results/phase2/figures/gap_closed_hgb_{biased_invamount,scar}.png`.

## TL;DR

- **Cleanlab fails the decision-gate at biased r=0.50** — the cell with the largest gap to close. Best gap-closed at that cell is ~0.15 for SMOTE, well below the 0.30 threshold from the evaluation protocol.
- **At biased r=0.30, cleanlab_drop shows real signal** — closes ~39% of the gap on SMOTE and ~100% on class_weight (overshoots clean baseline). Promising but noisy on 3 runs.
- **Cleanlab's intrinsic accuracy is much weaker on real-feature data than on synthetic.** Smoke test on synthetic data: P@K = 0.71. On the actual fraud dataset: P@K = 0.13–0.30 depending on cell. Gets *worse* exactly where remediation matters most (biased r=0.50: P@K = 0.13).
- **`cleanlab_relabel` is consistently harmful** when paired with strong rebalancing (SMOTE, class_weight) under biased noise. It introduces more noise (via wrong relabels) than it removes.

This is precisely Priya's #3 objection landing on data: **Cleanlab finds disagreement between the model and the label, not noise.** Under biased noise the flipped rows are the rows the model is structurally uncertain about — exactly the rows Cleanlab cannot reliably distinguish from generic hard examples.

## Intrinsic — label recovery (Precision@K)

K = number of actually-flipped positives in the train fold (98 at r=0.30, ~164 at r=0.50). Cleanlab's top-K most-suspect rows:

| Cell                       | n_flipped | n_suspects (mean) | Precision@K (mean) |
|----------------------------|----------:|------------------:|-------------------:|
| SCAR r=0.30                | 98        | 388               | **0.293**          |
| SCAR r=0.50                | 164       | 432               | 0.262              |
| biased r=0.30              | 98        | 247               | 0.218              |
| biased r=0.50              | 164       | 227               | **0.130** ← worst  |

Two patterns:
- **Cleanlab over-flags by 1.4–4× the actual count.** This isn't a tuning artifact — confident-learning specifically chooses to be conservative (flag many candidates, let downstream cleaning rule them out). On a well-separated dataset like ours, the false-positive rate is very high.
- **The harder the cell (biased + high rate), the lower the P@K.** Under biased noise the flipped rows live in the model's uncertainty zone, so Cleanlab's "self-confidence" signal — which IS model uncertainty by construction — can't separate them from genuinely-hard true negatives.

## Extrinsic — PR-AUC on clean test fold

### Biased inverse-Amount noise (the regime that matters)

| Strategy     | Cell  | none (noised) | cleanlab_drop | cleanlab_relabel | clean baseline |
|--------------|-------|--------------:|--------------:|-----------------:|---------------:|
| baseline     | r=0.30 | 0.379         | 0.396 (+0.09) | 0.453 (+0.38) ✓  | 0.573          |
| baseline     | r=0.50 | 0.369         | 0.326 (−0.21) | 0.270 (−0.49)    | 0.573          |
| **class_weight** | **r=0.30** | **0.665** | **0.745 (+1.04) ✓✓** | 0.658 (−0.09)    | 0.742          |
| class_weight | r=0.50 | 0.564         | 0.590 (+0.15) | 0.605 (+0.23)    | 0.742          |
| **smote**    | **r=0.30** | **0.753** | **0.782 (+0.39) ✓** | 0.638 (−1.54) ✗ | 0.827          |
| smote        | r=0.50 | 0.573         | 0.599 (+0.10) | 0.503 (−0.28)    | 0.827          |
| undersample  | r=0.30 | 0.697         | 0.731 (n/a)   | 0.701 (n/a)      | 0.682          |
| undersample  | r=0.50 | 0.636         | 0.636 (−0.02) | 0.601 (−0.78)    | 0.682          |

(Numbers in parens are gap-closed. `n/a` for undersample at r=0.30 because the noised baseline 0.697 is *higher* than the clean baseline 0.682 — there is no gap to close, so the ratio is meaningless.)

### SCAR noise

Gap-closed numbers under SCAR are unstable because the clean→noised gap is tiny (e.g. SMOTE: 0.832 → 0.823 at r=0.30 — a 0.009 absolute drop). Small absolute movements in the remediated PR-AUC yield huge gap-closed ratios. Direct PR-AUC inspection:

- SMOTE drops barely at all under SCAR; both remediations hover around the noised baseline.
- The visible "31× gap-closed" entry for SMOTE+relabel @ scar r=0.30 is 0.832 vs. 0.685 — a 0.147 *drop*, but the denominator is only 0.005 so the ratio explodes. This is why we report decision gates against absolute PR-AUC lift, not gap-closed alone, when the gap is small.

## Decision-gate status (per `evaluation_protocol.md`)

For each (strategy, remediation) at biased r=0.50 (the priority cell):

| Strategy     | Remediation       | Gap-closed | ≥ 0.30 gate | Direction (sign) |
|--------------|-------------------|-----------:|:-----------:|:-----------------:|
| baseline     | cleanlab_drop     | −0.21      |     ✗       |     ✗             |
| baseline     | cleanlab_relabel  | −0.49      |     ✗       |     ✗             |
| class_weight | cleanlab_drop     | +0.15      |     ✗       |     ✓             |
| class_weight | cleanlab_relabel  | +0.23      |     ✗       |     ✓             |
| smote        | cleanlab_drop     | +0.10      |     ✗       |     ✓             |
| smote        | cleanlab_relabel  | −0.28      |     ✗       |     ✗             |
| undersample  | cleanlab_drop     | −0.02      |     ✗       |     ✗             |
| undersample  | cleanlab_relabel  | −0.78      |     ✗       |     ✗             |

**Zero (strategy × remediation) combinations clear the 30% gap-closed gate at the priority cell.** Three combinations are at least directionally positive (smote+drop, class_weight+drop, class_weight+relabel) but all under +0.25 — within the noise band of a 3-run experiment.

At biased r=0.30 (medium stress), two combinations clear:
- class_weight + cleanlab_drop: gap-closed +1.04 (overshoots clean baseline)
- smote + cleanlab_drop: gap-closed +0.39

But the variance on 3 runs is large (pr_auc_std 0.03–0.08 vs. effect size 0.03–0.08), so these need 3+ seeds before they're trustworthy.

## What to make of this

1. **Cleanlab's signal degrades in exactly the regime where we need it.** Under SCAR (where noise is benign anyway), Cleanlab works moderately. Under heavy biased noise (where the gap is large), it doesn't. This is the worst possible failure mode: a method that helps when help isn't needed.

2. **Drop > Relabel.** Across nearly every cell, dropping suspects is better than relabeling them — because relabeling propagates Cleanlab's mistakes (false positives become asserted positives in training). When P@K is 0.13–0.22, four out of five "relabels" are wrong.

3. **The strongest single positive result is class_weight + drop at biased r=0.30.** Lifting from 0.665 → 0.745, statistically eating the entire clean→noised gap. If this replicates with more seeds and folds, it's a real result worth shipping. Treat as a hypothesis pending confirmation, not a conclusion.

4. **The mechanism is consistent with theory.** Confident learning identifies labels the model strongly disagrees with. The biased-noise flipped rows are by construction the ones the model would be uncertain about (low Amount, faint V-pattern). The disagreement signal is too weak to separate them from genuinely-hard negatives.

## Stop-condition status

Per `PLAN.md` and Priya's stop conditions:

- "If H0-A (no gain over well-tuned baseline) is not rejected after one cleaning method and one reweighting method, stop." — **Not yet rejected** for Cleanlab. We have not run a reweighting method (nnPU / forward-correction) yet.
- "If flagged 'noisy negatives' have <60% agreement across two independent detection methods, stop." — Pending. Need second method (k-NN proxy) before this gate can fire.
- "If absolute PR-AUC lift is <0.01 even when statistically significant, stop." — Mixed. Best lift (class_weight + drop @ biased r=0.30) is +0.080 — clears. Worst (drop on smote @ biased r=0.50) is +0.026 — clears. But neither is statistically significant on 3 runs.
- "If cleaned-model precision-at-fixed-recall drops in any fraud-amount quartile, stop." — Not yet evaluated; requires per-quartile breakdown of test predictions.

## Proposed next steps

In priority order:

1. **Run nnPU (E3)** as the second remediation method. It is mechanistically distinct from Cleanlab — instead of identifying noisy rows, it modifies the loss function to be unbiased under PU contamination. If nnPU also fails the gate at biased r=0.50, the case for "label noise on this dataset cannot be remediated by algorithmic methods alone" becomes strong, and we should pivot to the investigator-in-the-loop track (E8).
2. **Replicate the promising r=0.30 cells with 3 seeds.** class_weight + cleanlab_drop closing 100% of the gap at biased r=0.30 needs to survive seed variance before we report it as a finding.
3. **Add the k-NN entity-proxy method (D2) to enable cross-method agreement diagnostic.** If Cleanlab and k-NN flag overlapping suspect sets, that's evidence the suspects are real noise (not just model idiosyncrasies). If <60% overlap, Priya's stop condition fires.
4. **Implement per-Amount-quartile precision evaluation.** A method that gains aggregate PR-AUC but loses precision on the small-Amount fraud quartile is regressing on what we actually care about. This is a binding constraint we have not yet evaluated.

## Caveats

- 3 runs per cell. Variance is wide enough that any single cell's result could move ±0.05 PR-AUC with a different seed.
- HGB only. Logistic regression may have a different remediation profile (likely worse — its noised baselines were also barely changed).
- Cleanlab default settings (`filter_by="prune_by_noise_rate"`, no class-imbalance adjustment). On a 0.17%-positive dataset this default may be miscalibrated. A second pass with `filter_by="confident_learning"` and a class-balanced threshold might recover signal.
- 3 inner-CV folds for OOF probabilities. 5 folds would give Cleanlab better self-confidence estimates at modest extra compute.
