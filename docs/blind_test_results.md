# Blind Test Results (Nov Task 14, #72)

Owner: Leo · Model: frozen tuned XGBoost, seed 42 (#71, SHA256 `580E2A20…C73A8`) · Blind test: days 152 to 181, 85,430 transactions, 2,994 frauds (3.50%) worth $457,436 · Scored once on Dec 1, 2026 at 21:08 UTC

The blind test is the last month of the labeled data. It was kept sealed while every model was built, tuned and chosen. This page reports the **one** scoring run of the frozen final model, with every setting fixed beforehand on validation.

## How the run was protected

1. **The model was frozen first.** The final model, its feature set, its seed and its boosting rounds were chosen on validation and recorded on #71 with a file hash.
2. **The serving policy was frozen and pushed before scoring.** The Platt calibrator (slope 0.692, intercept 0.045) and the 1% and 5% thresholds were fitted on validation and pushed to GitHub in commit `e60f98c` (`results/operating_policy_task16.json`). The scoring script followed in commit `8c6bce5`. Both are on GitHub before the scoring run.
3. **One run, checked before reading any test row.** `scripts/score_blind_test.py` verified the model hash, that the policy file matched the pushed commit, and that preprocessing rebuilt from training rows reproduces all 85,044 validation scores exactly. Only then did it read the test rows, score them once and save the scores. Every metric here is computed from those saved scores. The script refuses to score a second time.
4. **Nothing was changed after seeing the results.** No model, preprocessing, calibrator, threshold or cost was fitted or adjusted on test rows.

## Headline: blind test vs validation

| Metric | Blind test (days 152 to 181) | Validation (days 122 to 151) |
|---|---|---|
| AUPRC | **0.588** | 0.680 |
| ROC-AUC | 0.911 | 0.936 |
| KS | 0.668 | 0.745 |
| Fraud cases caught in the top 1% | 26.0% | 28.3% |
| Fraud cases caught in the top 5% | 63.0% | 70.8% |
| Fraud dollars caught in the top 1% (ranked by probability) | 16.7% | 21.7% |
| Fraud dollars caught in the top 5% (ranked by probability) | 59.6% | 70.1% |

## The business result: the frozen primary policy

The team's operating rule is a 1% daily review budget, ranked by expected loss (calibrated probability × (amount + $20)). Its threshold, **$107.74**, was frozen on validation.

| Frozen primary policy (expected loss ≥ $107.74) | Blind test | Validation |
|---|---|---|
| Fraud dollars caught | **44.1%** | 45.9% |
| Fraud cases caught | 16.9% | 18.3% |
| Precision | 53.2% | 61.9% |
| Transactions reviewed | 1.12% (32 a day) | 1.00% (28 a day) |
| Net savings over the month (placeholder costs) | **$207,240** | $217,447 |

At the 5% budget (expected loss ≥ $22.83), the frozen policy caught 72.2% of fraud dollars (validation 77.6%) and reviewed 5.56% of transactions. All four frozen policies, week-by-week drift and a fixed-daily-count comparison are in [operating_points.md](operating_points.md).

## What the comparison with validation shows

**Ranking quality drops one month out, as expected.** AUPRC fell from 0.680 to 0.588. This drift was visible before the blind test: on validation alone, the later half of the month scored lower than the earlier half (tuned XGBoost: 0.607 AUPRC on days 137 to 151, [final_model_comparison.md](final_model_comparison.md)), and Mohit's threshold calibration found fraud-dollar capture falling from 52% to 43% between the two halves ([threshold_calibration.md](threshold_calibration.md)). The blind test is a further month away from the training data.

**At an equal 1% budget, ranking by expected loss catches far more fraud dollars.** Reviewing a fixed 1% of each day's transactions (868 reviews over the month, 1.02% after rounding up each day), expected-loss ranking caught **39.2% of fraud dollars**, with **$183,543** net savings under the placeholder costs, against 16.0% of fraud dollars ($83,970) when ranking by fraud probability on the same budget. The frozen $107.74 threshold caught 44.1% (validation 45.9%), but it reviewed 1.12% of transactions rather than 1%, so part of that extra catch comes from the extra reviews. The equal-budget figure is the fair one to compare ([operating_points.md](operating_points.md)).

**The frozen threshold drifted.** It flagged 1.12% of transactions instead of 1%, and the share rose through the month (0.95% in week 1 to 1.30% in week 4). In practice that means about 3 more reviews a day than planned. This supports Mohit's recommendation to operate by a fixed daily review count and to recalibrate monthly.

## Where the model is weak

Recall at the frozen 5% threshold is 65.1% overall but about 44% on one group: **product code W transactions that arrive without an identity record or device type** (66,743 of 85,430 transactions; the three flagged segments overlap 99%). On transactions with identity data, desktop or mobile devices, or product codes C and R, recall is 78% to 87%. The same group holds 73% of the fraud dollars the primary policy misses. Details and every segment are in [robustness_by_segment.md](robustness_by_segment.md).

## Figures

![Precision-recall curve on the blind test](figures/november/blind_test/precision_recall_curve.png)

![Confusion matrices at the frozen 1% and 5% expected-loss thresholds](figures/november/blind_test/confusion_matrices_frozen_thresholds.png)

![Fraud dollar capture by review rate on the blind test](figures/november/blind_test/dollar_capture_table.png)

## Caveats

- **One month.** The blind test covers 30 days and 2,994 frauds. Week-level and small-segment numbers are noisy.
- **Placeholder costs.** The $20 chargeback fee and $5 review cost await advisor sign-off (#68). They change the dollar figures, not the ranking.
- **Validation numbers are slightly optimistic.** Hyperparameters, the model and the policy were all chosen on validation, so validation is not a clean estimate. That is exactly why the blind test was kept sealed.
- **Another model was scored on the blind test first.** On Dec 1, PR #100 trained an untuned baseline XGBoost (its registry line is timestamped 3:15 pm ET) and scored it on the blind test for a robustness analysis; the PR was opened at 3:45 pm ET. It is not the frozen model. The final model had already been frozen on #71 at 2:17 pm ET. The serving calibrator and thresholds were then computed mechanically from validation by a procedure fixed in advance (Mohit's Platt method and the preset 1% and 5% budgets), committed at 3:52 pm ET and pushed before the single scoring run at 4:08 pm ET. None of them used #100's results, and the frozen model's results above come from that one run.
- **Only the final model was blind-tested.** The runner-up log-odds stack is reported on validation only ([final_model_comparison.md](final_model_comparison.md)), because no LightGBM model file was saved.

## Files

- `scripts/freeze_operating_policy.py`, `results/operating_policy_task16.json`: the policy frozen on validation (commit `e60f98c`)
- `scripts/score_blind_test.py`: the one-time scoring run (commit `8c6bce5`), `results/blind_test_task14.json`, one line in `results/registry.jsonl`
- `scripts/report_operating_points.py`, `results/operating_points_task16.json`, [operating_points.md](operating_points.md) (#74)
- `scripts/robustness_by_segment_task19.py`, `results/robustness_task19.json`, [robustness_by_segment.md](robustness_by_segment.md) (#76, #50)
- Saved test scores stay local in `reports/blind_test/` and are not committed.
