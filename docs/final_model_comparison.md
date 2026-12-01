# Final Model Comparison on the Business Operating Point (Nov Task 13, #71)

Owner: Leo · Candidates: tuned XGBoost and the log-odds stack (XGBoost + LightGBM + CatBoost) · Seeds 42, 43, 44 · Validation days 137 to 151 (41,348 transactions, 1,355 frauds worth $204,537)

Task 12 (#70) compared the two candidates on AUPRC: the stack won by +0.0207 on average. Our business objective (`docs/threshold_calibration.md`) is a different number: at the **primary 1% review budget**, rank transactions by **expected loss** (calibrated probability × (amount + $20)) and maximize **net savings**. This compares the two candidates on that number.

## Decision rule (set before the numbers were computed)

- **The stack is clearly better** only if its 1% expected-loss net savings are higher than tuned XGBoost's in all 3 seeds **and** the bootstrap 95% interval of the difference is above zero in all 3 seeds.
- **Otherwise** it is a tie or worse at the operating point, and **tuned XGBoost is the final model** (simpler, explainable with SHAP, already wired into calibration and serving), with the stack as runner-up.

## Verdict

**Final model: tuned XGBoost. Runner-up: the log-odds stack.** The stack was ahead in all 3 seeds (+$6.1k on average over 15 days), but the 95% interval of the difference includes zero in all 3 seeds, so its lead isn't conclusive under the rule set in advance, and the simpler model stays final. The model was frozen on #71. The blind test (#72) scores tuned XGBoost only. The stack is reported on validation, because no LightGBM model file was saved.

## Primary: 1% review budget, ranked by expected loss (414 reviews, about 28 a day)

| Seed | XGBoost net savings | Stack net savings | Stack − XGBoost | 95% interval | Resamples with stack ahead |
|---|---|---|---|---|---|
| 42 | $84,536 | $92,361 | +$7,825 | −$275 to +$15,634 | 97% |
| 43 | $85,978 | $89,781 | +$3,803 | −$3,271 to +$12,289 | 78% |
| 44 | $85,730 | $92,321 | +$6,590 | −$183 to +$15,720 | 97% |
| **Mean** | **$85,415** | **$91,488** | **+$6,073** | | |

| Mean over seeds | Fraud dollars caught | Fraud cases caught | Precision | Legit customers flagged |
|---|---|---|---|---|
| Tuned XGBoost | $82,805 (40.5%) | 17.3% | 56.5% | 0.45% |
| Log-odds stack | $88,551 (43.3%) | 18.5% | 60.5% | 0.41% |

Fraud dollars caught gives the same picture: the stack is ahead in every seed, and the 95% interval of the difference includes zero in every seed.

## Secondary: 5% review budget, ranked by expected loss (2,068 reviews, about 138 a day)

| Seed | XGBoost net savings | Stack net savings | Stack − XGBoost |
|---|---|---|---|
| 42 | $146,302 | $151,814 | +$5,512 |
| 43 | $147,927 | $153,976 | +$6,049 |
| 44 | $149,400 | $153,205 | +$3,806 |
| **Mean** | **$147,876** | **$152,998** | **+$5,122** |

Mean fraud dollars caught: 70.1% for XGBoost, 72.1% for the stack.

## Ranking by fraud probability instead (mean over seeds)

| Budget | XGBoost net savings | Stack net savings | Fraud cases caught, XGBoost vs stack |
|---|---|---|---|
| 1% | $45,358 | $45,177 | 28.1% vs 28.2% |
| 5% | $134,871 | $138,277 | 65.4% vs 66.6% |

At 1% the two are tied when ranking by probability, as Task 12 found. Ranking by expected loss roughly doubles net savings for both models, which confirms Mohit's recommendation.

## How it was computed

1. Saved validation scores per seed: tuned XGBoost from the same files the stack used as inputs (`reports/ensemble/seedNN.json`), and the `logodds_stack` column of `reports/ensemble/seedNN/valid_scores.parquet`.
2. Judge half only (days 137 to 151). The stack was fitted on days 122 to 136, so scoring it there would be in-sample.
3. Both models calibrated the same way inside the judge half with `fraud.thresholds.platt_crossfit`, then `operating_point` at 1% and 5% with both rankings. Mohit's functions are used unchanged, with the same cost model ($20 chargeback fee, $5 per review).
4. Paired bootstrap at 1% with expected-loss ranking: 1,000 resamples of judge-half rows (seed 0), both models on the same resample, calibrated probabilities held fixed.

## Checks

- Validation totals match `docs/threshold_calibration.md` exactly (85,044 rows, 2,884 frauds, $459,845).
- Judge half has 41,348 rows in every seed, contains no test IDs, and the saved judge-half AUPRC of both candidates (Task 12) is reproduced.
- Mohit's method on our seed 42 XGBoost (calibrate on the full validation window, report the second half at 1% expected loss) gives a $107.45 threshold and 40.5% of fraud dollars, against $105.93 and 42.8% in his saved table. The gap is expected: see the first caveat.

## Caveats

- **XGBoost scores are from the Nov 3 rerun** (seed 42 validation AUPRC 0.6801), not Mohit's Oct 20 run (0.6824), because the stack was built on the Nov 3 files. Both candidates use the same runs, so the comparison is fair, but these XGBoost numbers sit a few points below the October headline (48% of fraud dollars, $226k a month).
- **Close call.** In seeds 42 and 44 the interval misses zero by under $300, and 97% of resamples favor the stack. The rule was set in advance and is applied as written.
- **Small window.** 15 days, 414 reviews at 1%. Dollar results are sensitive to a few large frauds.
- **Calibration held fixed in the bootstrap.** Each resample reuses the Platt calibration fitted once on the judge half. Refitting it on every resample would add calibration uncertainty and most likely widen the intervals. They already include zero, so this wouldn't change the verdict.
- **Blind test pending, XGBoost only.** #72 scores tuned XGBoost once on days 152 to 182. The stack can't be scored there without a saved LightGBM model, so its comparison stays on validation.
- Cost figures are the placeholders from the business objective.

## Files

- `scripts/compare_final_candidates.py` (rerunnable; refuses to overwrite its results file)
- `results/final_model_comparison_task13.json` (every number per seed, the means, the bootstrap intervals, the rule and the verdict)
- No line added to `results/registry.jsonl`: this analyses saved scores and trains nothing.
