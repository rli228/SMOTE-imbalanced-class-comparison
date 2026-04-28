# Cost matrix — TO FILL IN BEFORE PHASE 2

Per Priya's objection, the sprint should not proceed to modeling experiments without filling in the following numbers. If any cell is unknown, the team either estimates a plausible range or escalates.

| Quantity | Value | Source / justification |
|----------|-------|------------------------|
| Expected loss per missed fraud ($/txn) | _TBD_ | e.g., dataset shows `Amount` distribution; production uses actual chargeback + operational write-off. |
| Expected cost per false-positive investigation ($/txn) | _TBD_ | analyst time × loaded rate + customer friction opportunity cost. |
| Alert-volume budget (txns/day that ops can review) | _TBD_ | current ops capacity. |
| Minimum actionable PR-AUC delta | _TBD_ | derived: (dollar value of cleared marginal fraud − cost of marginal review) ÷ marginal txns per PR-AUC point. |
| Acceptable recall floor | _TBD_ | regulatory / risk-policy constraint if any. |
| Max latency at inference (ms) | _TBD_ | online scoring SLA. |

Once this table is filled in, the Phase 2 stop conditions in `PLAN.md` gain dollar-denominated equivalents, and the final write-up translates its PR-AUC claims into dollars.

## For the public-dataset version of this project

The Kaggle credit-card fraud dataset does not come with operational cost numbers. For this sprint's purposes we will use **placeholder values** and clearly label downstream conclusions as methodological, not business, claims:

| Quantity | Placeholder | Note |
|----------|-------------|------|
| Expected loss per missed fraud | mean(`Amount` \| `Class=1`) = ~$122 | Empirical; dataset artifact. |
| Expected FP investigation cost | $5 | Conventional anchor in fraud-ops literature. |
| Alert-volume budget | 0.1% of daily volume | Chosen to match our 0.80 recall operating point. |
| Min actionable PR-AUC delta | 0.01 | Matches Priya's stop condition. |

In any production write-up these get replaced with real numbers or stripped.
