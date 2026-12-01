# Operating Points of the Frozen Policy on the Blind Test (Nov Task 16, #74)

Model: frozen tuned XGBoost (#71) · Policy: `results/operating_policy_task16.json`, frozen on validation in commit `e60f98c` before the blind test was scored · Blind test: 85,430 transactions over 30 days, 2,994 frauds worth $457,436

Each threshold below was set on validation and applied to the blind test **unchanged** (flag when the ranking value is at least the threshold). Costs are the placeholders from the business objective ($20 chargeback fee per missed fraud, $5 per review) until advisor sign-off (#68).

## Frozen thresholds: blind test vs validation

| Budget and ranking | Threshold | Reviewed (test) | Reviews a day, test vs validation | Fraud dollars caught, test vs validation | Fraud cases caught, test vs validation | Precision, test vs validation | Net savings over 30 days, test vs validation |
|---|---|---|---|---|---|---|---|
| 1%, expected loss | $107.74 | 1.12% | 32 vs 28 | 44.1% vs 45.9% | 16.9% vs 18.3% | 53.2% vs 61.9% | $207,240 vs $217,447 |
| 5%, expected loss | $22.83 | 5.56% | 158 vs 142 | 72.2% vs 77.6% | 57.4% vs 63.3% | 36.2% vs 42.9% | $341,080 vs $372,078 |
| 1%, fraud probability | 0.9131 | 1.00% | 28 vs 28 | 16.6% vs 21.7% | 25.9% vs 28.3% | 91.0% vs 95.9% | $87,313 vs $111,905 |
| 5%, fraud probability | 0.1157 | 5.76% | 164 vs 142 | 61.8% vs 70.1% | 65.1% vs 70.8% | 39.6% vs 48.0% | $297,073 vs $342,093 |

Legitimate customers flagged (false positive rate) on the blind test: 0.54% at 1%, expected loss; 3.67% at 5%, expected loss; 0.09% at 1%, fraud probability; 3.61% at 5%, fraud probability.

## Drift over the test month (frozen thresholds, week by week)

| Policy | Week | Days | Reviewed | Reviews a day | Fraud dollars caught | Fraud cases caught | Precision |
|---|---|---|---|---|---|---|---|
| 1%, expected loss | 1 | 7 | 0.95% | 29 | 41.7% | 15.8% | 50.0% |
| 1%, expected loss | 2 | 7 | 1.06% | 31 | 40.9% | 16.5% | 48.6% |
| 1%, expected loss | 3 | 7 | 1.03% | 30 | 37.0% | 14.0% | 51.2% |
| 1%, expected loss | 4 | 7 | 1.30% | 33 | 52.0% | 20.5% | 62.1% |
| 1%, expected loss | 5 | 2 | 1.64% | 45 | 52.9% | 19.9% | 53.3% |
| 5%, expected loss | 1 | 7 | 5.22% | 156 | 69.8% | 59.5% | 34.3% |
| 5%, expected loss | 2 | 7 | 5.32% | 158 | 70.5% | 56.0% | 32.7% |
| 5%, expected loss | 3 | 7 | 5.22% | 152 | 64.7% | 50.3% | 36.6% |
| 5%, expected loss | 4 | 7 | 6.36% | 162 | 80.2% | 66.3% | 41.1% |
| 5%, expected loss | 5 | 2 | 6.37% | 175 | 78.7% | 53.1% | 36.6% |

## For comparison: a fixed daily review count

Mohit's threshold calibration recommends operating by daily review count rather than a frozen threshold (`docs/threshold_calibration.md`). The rule below was stated in advance (each day, review the top 1% or 5% of that day's transactions by the same ranking), so it involves no choice made on test rows.

| Budget and ranking | Frozen threshold: reviewed, fraud dollars, net savings | Fixed daily count: reviewed, fraud dollars, net savings |
|---|---|---|
| 1%, expected loss | 1.12%, 44.1%, $207,240 | 1.02%, 39.2%, $183,543 |
| 5%, expected loss | 5.56%, 72.2%, $341,080 | 5.02%, 70.3%, $332,069 |
| 1%, fraud probability | 1.00%, 16.6%, $87,313 | 1.02%, 16.0%, $83,970 |
| 5%, fraud probability | 5.76%, 61.8%, $297,073 | 5.02%, 57.4%, $278,600 |

The two rules do not review the same number of transactions: where the frozen threshold reviewed more than planned, part of its extra catch comes from the extra reviews. The fixed daily count keeps analyst workload on budget; the frozen threshold lets it drift with the scores.

## Caveats

- Costs are placeholders until #68. Different costs change the dollar figures, not the ranking.
- A frozen threshold reviews more or fewer transactions than planned when scores drift; the realized review rate above is the honest measure of analyst workload.
- One blind month. Week-level numbers rest on a few hundred frauds each, so small week-to-week moves are noise.

## Files

- `scripts/report_operating_points.py` (reads the saved scores; never scores)
- `results/operating_points_task16.json`
