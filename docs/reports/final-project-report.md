# Banking 1A Final Project Report

Break Through Tech AI Studio · Mastercard challenge · December 2026

## Decision and result

A fraud analyst has a fixed number of reviews available each day. Banking 1A tested whether those reviews capture more fraud dollars when ordered by expected loss rather than fraud probability. The expected-loss score is calibrated probability × (payment amount + assumed chargeback fee).

On the 30-day blind period, both rankings used **868 reviews**, or 1.02% after rounding the daily quota. Expected loss captured **39.2%** of fraud dollars. Probability ranking captured **16.0%** and caught more fraud cases. Choose the ranking based on the operating objective.

| Ranking at the nominal 1% daily target | Reviews | Fraud dollars captured | Fraud cases caught | Alert precision | Estimated net savings |
|---|---:|---:|---:|---:|---:|
| Expected loss | 868 | 39.2% | 14.7% | 50.6% | $183,543 |
| Fraud probability | 868 | 16.0% | 25.0% | 86.3% | $83,970 |

Fraud-dollar capture is the amount of labeled fraud in reviewed payments divided by all labeled fraud dollars. Net savings assumes reviewing a fraudulent payment prevents its loss, each review costs $5, and each missed fraud incurs a $20 chargeback fee. These are placeholder costs. At the nominal 5% daily target, both methods used 4,285 reviews, with 70.3% versus 57.4% of fraud dollars captured.

[Operating points and source data](../operating_points.md) · [Structured results](../../results/operating_points_task16.json)

## Data and model selection

The IEEE-CIS/Vesta dataset contains 590,540 labeled transactions. The chronological split assigned 420,066 to training, 85,044 to validation and 85,430 to the blind month. The final tuned XGBoost model uses 445 features. Derived features include payment amount and time transformations, training-frequency encodings and normalized time deltas. An earlier-activity proxy reduced mean AUPRC by 0.0041 over three matched validation seeds.

Tuned XGBoost reached 0.682 mean validation AUPRC over three seeds. The log-odds stack had higher AUPRC on the later half of validation, where the stack was judged. Its estimated savings advantage at the 1% policy had bootstrap intervals crossing zero on all three seeds. 1A selected the simpler tuned XGBoost configuration. The frozen seed-42 model went from **0.680 validation AUPRC** to **0.588 blind AUPRC**. The blind month contained 2,994 frauds (3.50%) and $457,436 in labeled fraud amounts.

The final model, feature set and boosting rounds were frozen before its blind scoring run. The team fitted its Platt calibration and policy on validation. An untuned baseline XGBoost run accessed the blind set earlier. Its results were separate from the final model’s frozen settings and scoring run.

[Dataset](../DATA.md) · [History ablation](../xgboost_history_results.md) · [Final model comparison](../final_model_comparison.md) · [Blind-test provenance](../blind_test_results.md)

## Capacity and coverage

The validation-set expected-loss cutoff of **$107.74** flagged 953 blind-month payments, or **1.12%**, and captured **44.1%** of fraud dollars. Its 85 additional reviews are part of the operating result. A daily quota makes staffing explicit, while a cutoff’s effective review rate changes with the score distribution.

At the frozen 5% probability cutoff, recall was **65.1%** overall and **43.8%** among product W transactions with neither an identity record nor a device type. This overlapping group made up 66,743 payments. The result describes one blind month on anonymized data. A pilot should monitor realized workload, fraud dollars, case recall and legitimate alerts, and confirm costs and prevention assumptions.

[Model card](../model_card.md) · [Segment analysis](../robustness_by_segment.md)

## What the demo validates

- **Review policy** compares the archived 1% and 5% operating points under fixed daily quotas and frozen cutoffs.
- **Sample queue** uses six illustrative payments to show how a different ranking changes which payments receive review.
- **Transaction scoring** uses the frozen XGBoost model on synthetic inputs and displays calibrated probability, expected loss, the model cutoff decision and TreeSHAP reason codes. Reason codes describe model contributions.
- **Batch scoring** checks consistent scoring configuration before exporting selected rows, including their rank, model ID, queue ranking and cutoff.

The original booster’s SHA-256 and training split were verified. A fresh export reproduced the committed calibration deciles and four operating points across all 85,044 validation rows. Browser checks covered desktop, mobile, the local scoring API and ranked CSV export. Three simultaneous 100-payment requests returned identical, ordered predictions and explanations. The repository test suite passed 148 tests.

[Run the demo](../dashboard.md) · [Scoring API](../scoring_api.md) · [Local model export](../../scripts/export_final_model.py)
