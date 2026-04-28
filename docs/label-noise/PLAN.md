# Handling Label Noise in Production Fraud Detection

**Branch:** `label-noise`
**Status:** Planning — no experiments run yet
**Stakeholders:** Rina (DS / shippable), Marcus (research / rigor), Devon (fraud-ops / domain), Priya (devil's advocate)

---

## Problem statement

In production, the positive class (fraud) is relatively trustworthy — a label of `1` usually came from a chargeback, investigator confirmation, or customer report. The negative class is **not** "confirmed clean"; it is "not yet caught." Some unknown fraction of label-0 transactions are undetected fraud: delayed chargebacks, analyst misses, or fraud that never trips any rule.

Formally (from Marcus): let $(X, Y, \tilde{Y})$ with true label $Y \in \{0,1\}$ and observed label $\tilde{Y}$. We assume

- $P(\tilde{Y}=1 \mid Y=0) = \rho_- \approx 0$ (positives are trustworthy)
- $P(\tilde{Y}=0 \mid Y=1) = \rho_+ > 0$ (some true fraud is labeled clean)

This is a single-sided class-conditional noise setting, formally equivalent under the SCAR assumption (Elkan & Noto 2008) to Positive-Unlabeled learning where "P" is the confirmed-positive set and "U" is the mixture we call "negatives."

### Why this matters for the baseline work

Our prior benchmarks (SMOTE + HGB reaching PR-AUC 0.842) were computed against $\tilde{Y}$, not $Y$. A classifier that correctly surfaces hidden fraud will look *worse* on $\tilde{Y}$. Without a ground-truth-aware protocol, we cannot distinguish "better at the task" from "better at matching our labels."

---

## The four perspectives

### Rina (pragmatist)

Wants to reuse the existing HGB + SMOTE backbone and layer noise handling on top. Prioritizes mature libraries and a defensible pipeline shipped this week.

> Cleanlab is the obvious first stop — it's mature, works with any sklearn-compatible probabilistic classifier, and gives us a ranked list of suspect negatives we can actually hand to ops.

**Her three experiments:**
- **R1: Cleanlab audit + retrain** — out-of-fold `predict_proba` → `cleanlab.filter.find_label_issues` → remove or relabel the most-suspect negatives, retrain, compare PR-AUC.
- **R2: PU-learning wrapper** — `pulearn.ElkanotoPuClassifier` or `BaggingPuClassifier` around our HGB, evaluated on synthetically-noised folds (flip known fractions of positives to negatives).
- **R3: Noise-aware sample weighting** — use Cleanlab self-confidence to soft-downweight suspicious negatives in HGB's `sample_weight`, instead of hard-removing them.

**Her one concern:** leakage in the noise-cleaning step. Cleanlab's out-of-fold probabilities have to come from a CV **nested inside** our outer evaluation CV, or every reported lift will be inflated.

### Marcus (researcher)

Commits to the PU framing because the asymmetry is structural — throwing away the "positives are clean" information by treating this as symmetric CCN would waste the strongest signal we have. The central identifiability challenge is the class prior $\pi = P(Y=1)$: without it, the PU risk is unidentifiable up to an additive constant (du Plessis et al. 2014).

**His three experiments:**
- **M1: nnPU loss with KM2 prior estimation** — non-negative PU risk (Kiryo et al. 2017) on HGB features, with $\hat{\pi}$ from Ramaswamy et al. 2016's KM2 mixture-proportion estimator. Sanity-check $\hat{\pi}$ against the chargeback base rate as a lower bound.
- **M2: Forward-correction as CCN robustness check** — Patrini et al. 2017 loss correction with noise-transition matrix restricted to $T_{10} = \rho_+, T_{01} = 0$. Anchor-point estimation of $\rho_+$. Used as a *cross-check*: if nnPU and forward correction disagree sharply on top-decile rankings (Kendall $\tau < 0.7$), our estimands are wrong, not the methods.
- **M3: Class-prior sensitivity sweep** — run nnPU over $\pi \in [0.0017, 0.02]$. Monotone-concave PR-AUC with a plateau ⇒ robust. Knife-edge sensitivity ⇒ no plug-in estimator is trustworthy and we escalate to two-stage EM (Bekker & Davis 2020).

**His evaluation insistence:** PU-adjusted PR-AUC (Jain et al. 2017 / Claesen et al. 2015) — estimate recall directly from the confirmed-positive set (unbiased under SCAR), estimate precision using $\hat{\pi}$ to reweight the unlabeled set, bootstrap over both the sample and $\hat{\pi}$. Anything else is measuring label noise, not model quality.

### Devon (fraud-ops)

Reframes the whole problem: this isn't just label noise, it's **censored-outcome classification** dressed up as binary classification. The "clean" label is really "unresolved" — chargebacks mature over 45–120 days, investigator queues triage by dollar amount and rule hits, and the features fraud actually fires on (entity-level velocity, device fingerprints, same-PAN-many-merchants) aren't in V1..V28 at all.

**His three experiments:**
- **D1: Label-maturity cohorting** — split by `Time`; track how the "positive rate" in supposed-negatives changes with cohort age. In production this is 0–30d / 30–90d / 90–180d; in this dataset (2 days total) it's a proxy. Gives an empirical lower bound on $\rho_+$ that directly calibrates Marcus's $\hat{\pi}$.
- **D2: k-NN entity proxy for near-duplicate propagation** — for each labeled-1, pull k=5–20 nearest neighbors in V-space within a tight time window. Hypothesis: neighbors of positives have a fraud rate 10–50× the base rate, even among current negatives. Produces a ranked list of probable hidden positives.
- **D3: Rule-residual anomaly prior** — proxy fraud rules (high Amount + off-hours Time + low-density V-space via IsolationForest), score negatives by anomaly **after** removing rule-caught positives. Train with a rule-aware sample weight.

**His reality check:** the fastest path to real relabeled data is to build a ranked "suspicious negatives" tool (D2's output) and hand it to investigators. A week of analyst review gives 50–150 hard-relabeled rows — which is exactly what Marcus needs to validate his noise model against, and which beats six months of PU theory elegance.

### Priya (devil's advocate)

Will not propose solutions. Her contribution is stop conditions, null hypotheses, and the strategic question the team is dodging.

**Assumptions she thinks are wrong:**
- Noise is one-directional (ignores friendly fraud / reversed positives).
- Noise rate is bounded — you haven't estimated it, you're about to spend a sprint chasing a possibly-rounding-error quantity.
- Cleanlab finds noise. It finds *disagreement between your model and the label*. You'll relabel your way into your own prior.
- The public dataset's noise profile resembles production. It doesn't.
- PR-AUC on the same noisy test set is a valid referee. If you clean training labels, the test labels are still noisy, and a PR-AUC lift might just mean your cleaner and classifier now agree on the test set's mistakes.
- SMOTE and label cleaning compose cleanly. They don't — SMOTE synthesizes around promoted-to-positive borderline cases and amplifies cleaner bias.

**Her three null hypotheses (must reject to ship):**
- **H0-A:** Label cleaning produces no gain over a well-tuned supervised baseline with calibrated thresholds. **Reject only if** paired 5×2 CV PR-AUC delta > +0.015 with p < 0.01 *and* the gain survives a temporal split.
- **H0-B:** Cleanlab-flagged "noise" is indistinguishable from hard-but-correctly-labeled examples. **Reject only if** flagged instances show a significantly different feature-distribution signature (KS test p < 0.01 on Amount/Time) from hard examples matched by predicted-probability decile.
- **H0-C:** Any PR-AUC improvement is reproducible under label perturbation. **Reject only if** the gain persists when synthetic noise is injected at 0.5%, 1%, 2% and the method ranking is stable.

**Her stop conditions:**
- If H0-A is not rejected after one cleaning method and one reweighting method → stop.
- If flagged "noisy negatives" have <60% agreement across two independent detection methods → stop.
- If the absolute PR-AUC lift is <0.01 even when statistically significant → stop.
- If cleaned-model precision-at-fixed-recall drops in any fraud-amount quartile → stop.

**The question the team hasn't asked:** what decision does a 0.02 PR-AUC improvement actually change? Nobody on this team has defined the downstream cost matrix — dollar value of a missed fraud, operational cost of a false-positive investigation, alert-volume budget. Until you can map PR-AUC to a decision a human or system actually makes, you're tuning a metric.

---

## Consolidated roadmap

Priya's objections are installed as structural constraints on the plan, not as a postmortem appendix. Marcus's PU-adjusted evaluation becomes the shared referee. Rina's nested-CV discipline is the ground rule for every model-training experiment. Devon's domain re-framing (censored outcomes, not noisy labels) shifts what counts as a successful outcome.

### Phase 0 — Prerequisites (before any modeling)

- **P0.1 Cost-matrix definition (Priya's question).** Write down the numbers: expected loss per missed fraud (µ + distribution), review cost per investigated transaction, alert-volume budget, minimum actionable PR-AUC delta. *Deliverable: `docs/label-noise/cost_matrix.md`.* If we cannot fill this in, halt the sprint and escalate — there's no point optimizing a metric whose business impact we can't translate.
- **P0.2 Noise-rate bracket.** Use Devon's label-maturity cohort analysis (D1) to produce an empirical lower bound on $\rho_+$. Use domain priors (chargeback dwell-time distribution) for an upper bound. *Deliverable: a 2-number interval for $\rho_+$, documented.*
- **P0.3 Shared evaluation protocol.** Implement PU-adjusted PR-AUC per Marcus's protocol (E1's Jain 2017 adjustment) as a reusable function in `src/evaluate.py`. Every Phase 2 experiment must report both the naive and PU-adjusted metric. *Deliverable: a function + unit test on a synthetic SCAR-noised dataset where the true metric is known.*

### Phase 1 — Synthetic-noise calibration (establish the methodology floor)

Before running any real-data experiment, we need to know how each method behaves when we know the ground truth. The full evaluation protocol — intrinsic vs. extrinsic metrics, noise distributions, folding discipline, decision gates — is locked down in **[`evaluation_protocol.md`](evaluation_protocol.md)**. Every experiment in this sprint MUST follow it.

- **P1.1 Synthetic-noise benchmark.** Starting from the current clean(ish) labels, inject noise at rates $\rho_+ \in \{0.005, 0.01, 0.02, 0.05, 0.10\}$ under **both SCAR and inverse-Amount biased distributions** (see `evaluation_protocol.md` § "Noise-injection distributions" — biased noise is what production actually looks like). For each cell, rerun all four baseline strategies (baseline, class_weight, SMOTE, undersample) + the three planned remediations (Cleanlab, nnPU, forward-correction). Record PR-AUC degradation curves on **clean-label test folds** and gap-closed ratios. *Deliverable: a table and plot showing which methods degrade gracefully under both distributions.*
- **P1.2 Method-agreement diagnostic.** For Cleanlab's flagged negatives and Devon's k-NN proxy's flagged negatives, compute the Jaccard / overlap on the synthetic-noise runs where we have oracle labels. Intrinsic metric (Precision@K vs. ground-truth flipped set) is scored per `evaluation_protocol.md` § "Intrinsic — label recovery". **If agreement is <60% even on synthetic data, Priya's stop-condition fires — we are not finding noise, we are finding model idiosyncrasies.**

This phase operationalizes H0-C (Priya) and rules out the weakest methods before we spend compute on real-data runs.

### Phase 2 — Real-data experiments (run in parallel once Phase 1 clears)

All experiments below use outer stratified 5-fold CV (unchanged from baseline work) with nested inner CV for any label-cleaning or prior-estimation step (Rina's discipline). All report both naive PR-AUC and PU-adjusted PR-AUC (Marcus's protocol).

| ID   | Source  | Method                                             | Estimand          | Primary hypothesis                                                             |
|------|---------|----------------------------------------------------|-------------------|--------------------------------------------------------------------------------|
| E1   | Rina    | Cleanlab audit + retrain (remove + relabel)        | —                 | Top-0.1–0.3% most-suspect negatives lift PR-AUC measurably without hurting R@0.8. |
| E2   | Rina    | Cleanlab self-confidence → `sample_weight`         | per-sample weights | Soft-downweighting ≥ hard-removal and more stable across folds.              |
| E3   | Marcus  | nnPU with KM2 prior $\hat{\pi}$                   | $\pi$              | Beats SMOTE+HGB on PU-adjusted PR-AUC by ≥ 0.03.                               |
| E4   | Marcus  | Forward-correction with $\hat{\rho}_+$            | $\rho_+$           | Top-decile ranking agrees with E3 (Kendall τ > 0.7). Used as cross-check, not competitor. |
| E5   | Marcus  | Class-prior sensitivity sweep for nnPU            | robustness         | PR-AUC monotone-concave in $\pi$ with a plateau ≥ 1 order of magnitude wide.    |
| E6   | Devon   | k-NN entity proxy, score negatives by proximity to positives | per-row risk score | Neighbors-of-positives fraud rate > 10× base rate even among current negatives. |
| E7   | Devon   | Rule-residual anomaly prior as sample weight      | per-row weight     | Better than E2 on PU-adjusted metric when rule features are informative.        |
| E8   | Devon   | **Investigator-in-the-loop relabel of top-K suspicious negatives (E1 ∪ E6)** | ground truth (partial) | Manual review confirms ≥ 20% of top-K as true fraud. Produces small clean-label set for final arbitration. |

**E8 is the linchpin.** Without real relabeled data, every other experiment is scored against contaminated labels and circular reasoning is unavoidable. Even a small (N=50–150) hand-reviewed set gives us an anchor for Marcus's prospective-audit validation.

### Phase 3 — Synthesis & decision

- Compute a ranking table across all methods on both naive and PU-adjusted metrics.
- Translate the winning method's improvement into the cost matrix from P0.1. If the dollar-impact point estimate does not clear the minimum actionable threshold, report and stop.
- Run Priya's four stop conditions as gates; any failure halts productionization even if PR-AUC improved.
- Write up honest results, including null outcomes.

---

## Decision gates (Priya's nulls, operationalized)

Every Phase 2 experiment submits the following before being marked "shipped":

- [ ] Gain is reproduced on synthetic noise at ≥ 3 different rates (H0-C gate).
- [ ] Paired 5×2 CV delta on PU-adjusted PR-AUC > +0.015 with p < 0.01 (H0-A gate).
- [ ] Flagged "noisy" instances show KS p < 0.01 vs. matched hard examples (H0-B gate).
- [ ] No precision-at-recall regression in any fraud-amount quartile (Priya stop condition #4).
- [ ] Absolute lift ≥ 0.01 in PU-adjusted PR-AUC (Priya stop condition #3).
- [ ] Cross-method flagging agreement ≥ 60% on at least one pair of remediation methods (Priya stop condition #2).

---

## Priority ordering & sprint shape

**Week 1:** P0.1, P0.2, P0.3, P1.1 (synthetic benchmark), D1 (maturity cohorting). Outcome: we either kill the sprint early on P0.1 grounds, or we have a calibrated noise-rate interval and a shared evaluation function.

**Week 2:** E1, E2, E3, E5, E6 in parallel. Checkpoint: do any methods clear the Week 1 PU-adjusted-PR-AUC bar on Phase 1 data? If zero methods clear after this week, trigger Priya's first stop condition and write the negative-results memo.

**Week 3:** E4 (cross-check), E7, E8 (the investigator-in-the-loop relabel — dependency on fraud-ops time). Final synthesis.

**Known risk to the timeline:** E8 depends on investigator availability. If ops cannot allocate review time, we ship with a caveat that our top-line metric is PU-adjusted PR-AUC only, without the prospective-audit anchor. That's strictly weaker evidence and we will say so.

---

## What we are explicitly NOT doing

- **Deep-learning approaches** (co-teaching, noise layers, label-smoothing networks). They may be better in the limit, but we have 284k rows with 30 tabular features; the marginal gain over HGB is small and the evaluation surface area is larger.
- **Semi-supervised self-training loops.** Too easy to amplify model bias; no clean-label anchor strong enough to trust. Revisit only if E8 delivers >500 hand-reviewed rows.
- **Symmetric-noise correction.** Our noise is structurally asymmetric; treating it as symmetric is a modeling error, not a simplification.
- **Improving the base classifier.** This sprint is about label quality, not model architecture. HGB stays fixed. If at the end we find the "noise" was actually a weak classifier, that's a finding — but not during these experiments.

---

## Glossary

- **PU learning** — Positive-Unlabeled: a classification setup where only one class (P) has reliable labels; the other class (U) is a mixture of true negatives and unlabeled positives.
- **SCAR** — Selected Completely At Random: the assumption that labeled positives are a random sample of all positives, independent of features.
- **CCN** — Class-Conditional Noise: label flips depend on the true class but not on features.
- **$\rho_+, \rho_-$** — flip rates from true-positive-labeled-negative and true-negative-labeled-positive respectively.
- **$\pi$** — class prior, $P(Y=1)$ in the true-label distribution.
- **nnPU** — non-negative PU loss (Kiryo et al. 2017); prevents overfitting in PU risk minimization.
- **KM2** — kernel-mean matching mixture-proportion estimator (Ramaswamy et al. 2016); estimates $\pi$ without parametric assumptions.
- **Forward correction** — loss correction by premultiplying softmax by the noise-transition matrix (Patrini et al. 2017).
- **Confident learning** — Northcutt et al. 2021; identifies likely label errors via self-confidence and class-conditional confusion estimates.

---

## References

- Bekker, J., & Davis, J. (2020). *Learning from positive and unlabeled data: a survey.* Machine Learning.
- Claesen, M., Davis, J., De Smet, F., & De Moor, B. (2015). *Assessing binary classifiers using only positive and unlabeled data.* arXiv:1504.06837.
- du Plessis, M. C., Niu, G., & Sugiyama, M. (2014). *Analysis of learning from positive and unlabeled data.* NeurIPS.
- Elkan, C., & Noto, K. (2008). *Learning classifiers from only positive and unlabeled data.* KDD.
- Jain, S., White, M., & Radivojac, P. (2016). *Estimating the class prior and posterior from noisy positives and unlabeled data.* NeurIPS.
- Jain, S., White, M., & Radivojac, P. (2017). *Recovering true classifier performance in positive-unlabeled learning.* AAAI.
- Kiryo, R., Niu, G., du Plessis, M. C., & Sugiyama, M. (2017). *Positive-Unlabeled learning with non-negative risk estimator.* NeurIPS.
- Menon, A. K., van Rooyen, B., Ong, C. S., & Williamson, R. C. (2015). *Learning from corrupted binary labels via class-probability estimation.* ICML.
- Natarajan, N., Dhillon, I. S., Ravikumar, P., & Tewari, A. (2013). *Learning with noisy labels.* NeurIPS.
- Northcutt, C. G., Jiang, L., & Chuang, I. L. (2021). *Confident learning: estimating uncertainty in dataset labels.* JAIR.
- Patrini, G., Rozza, A., Menon, A. K., Nock, R., & Qu, L. (2017). *Making deep neural networks robust to label noise: a loss correction approach.* CVPR.
- Ramaswamy, H., Scott, C., & Tewari, A. (2016). *Mixture proportion estimation via kernel embeddings of distributions.* ICML.
