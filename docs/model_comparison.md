# Model comparison on validation

November Task #20 ([issue #56](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/issues/56))

## Full validation

AUPRC is average precision. Full-validation results use 85,044 rows from the chronological validation period, days 122–151. The CSV preserves each run's split identifier. LightGBM runs used the recorded day-derived split. The native and explicit-encoding score exports were checked against the frozen validation IDs. The CatBoost JSON uses a day-derived split identifier, and the registry copy records the frozen split identifier with the same metrics.

| Configuration | Seeds | AUPRC | Sample SD | Recall at 1% review | Recall at 5% review |
|---|---:|---:|---:|---:|---:|
| XGBoost October tuned | 3 | **0.681792** | 0.000516 | 28.17% | **71.15%** |
| LightGBM refined tuning | 1 | 0.668340 | — | 28.12% | 69.76% |
| XGBoost November, no history | 3 | 0.667899 | 0.004194 | 28.13% | 70.15% |
| LightGBM first tuning pass | 1 | 0.665335 | — | 28.22% | 68.86% |
| XGBoost November, with history | 3 | 0.663788 | 0.007637 | 28.13% | 69.91% |
| XGBoost engineered baseline | 1 | 0.663713 | — | 28.22% | 69.83% |
| LightGBM native baseline | 1 | 0.662055 | — | 28.05% | 69.28% |
| LightGBM explicit encoding | 1 | 0.633808 | — | 27.46% | 66.64% |
| CatBoost baseline | 1 | 0.625721 | — | 27.43% | 66.50% |
| XGBoost raw baseline | 1 | 0.619526 | — | 27.77% | 65.81% |
| MLP focal loss | 3 | 0.536073 | 0.008085 | 25.21% | 60.07% |
| MLP weighted BCE + dropout | 1 | 0.524918 | — | 25.17% | 58.50% |
| MLP weighted BCE | 1 | 0.510541 | — | 24.48% | 57.28% |
| FT-Transformer | 1 | 0.470634 | — | 23.99% | 54.02% |
| Random forest | 1 | 0.453254 | — | 23.06% | 52.88% |
| Logistic regression | 1 | 0.383201 | — | 20.74% | 47.16% |

Single-seed rows use seed 42. Three-seed rows report the mean over seeds 42–44. Error bars show one sample SD, with no uncertainty estimate for single-seed runs. The October tuned XGBoost result leads full validation in both AUPRC and recall at 5% review. Relative to the engineered single-seed baseline, the tuned three-seed XGBoost mean is **+0.018079** AUPRC. LightGBM's refined tuning improved its single-seed baseline by **+0.006285**. These are validation comparisons after tuning.

![Full-validation AUPRC](figures/november/model_comparison/validation_auprc.png)

![Baseline versus tuned XGBoost and LightGBM](figures/november/model_comparison/baseline_vs_tuned.png)

![Full-validation recall at 1% and 5% budgets](figures/november/model_comparison/validation_review_recall.png)

## Fraud dollars captured and operating thresholds

The dollar-capture heatmaps use each model's score ranking at recorded review budgets and display mean ± sample SD in percentage points for multi-seed configurations. Refined and first-pass tuned LightGBM have no matched validation export containing amounts. The October operating-point panel separately compares calibrated probability ranking with expected-loss ranking for tuned XGBoost seed 42. At 1% review, expected loss captured **47.74%** of fraud dollars versus **21.41%** for probability ranking. The CSV includes both rankings' budget-specific cutoff values, which use different units.

![Fraud dollar capture by model and review budget](figures/november/model_comparison/validation_dollar_capture.png)

![October XGBoost capture by ranking strategy](figures/november/model_comparison/october_dollar_capture_by_ranking.png)

## History ablation

Adding history reduced November mean validation AUPRC from **0.667899** to **0.663788**. Paired changes for seeds 42, 43 and 44 were **−0.009393**, **−0.006172**, and **+0.003229**. No seed met the **+0.01** gate, so the Task #10 decision was to exclude history from final model consideration.

![Paired history-feature AUPRC and changes](figures/november/model_comparison/history_by_seed.png)

## Held-out ensemble period

The stackers fit on validation days 122–136 and were judged on days 137–151 (41,348 rows). These metrics have a separate cohort and no across-seed uncertainty estimate. The log-odds stack gained **+0.012881** AUPRC over its XGBoost input on those same rows. It had lower recall at 1% review than that input (27.97% versus 28.63%) and higher recall at 5% (67.16% versus 65.76%). Further confirmation is pending.

| Judge-half configuration | AUPRC |
|---|---:|
| Log-odds stack | **0.619769** |
| Log-odds average | 0.617036 |
| XGBoost input | 0.606887 |
| Rank average | 0.602886 |
| Rank stack | 0.602568 |
| LightGBM input | 0.584832 |
| CatBoost input | 0.539956 |

![Ensemble judge-half AUPRC and review-budget recall](figures/november/model_comparison/ensemble_judge_half.png)

![Ensemble judge-half dollar capture](figures/november/model_comparison/ensemble_dollar_capture.png)

The separate October XGBoost–MLP blend was exploratory and selected its weight on validation. Its best log-odds blend reached 0.6844 versus 0.6824 for XGBoost alone. It is outside the held-out ensemble comparison. [MLP blend report](mlp_baseline_results.md#does-it-help-the-ensemble)

## Precision–recall curves and confusion matrices

The PR plot uses the available LightGBM validation scores for explicit encoding, native baseline and first-pass tuning. Each export reproduces its recorded AUPRC. The first-pass tuning export has labels and scores without transaction IDs, so the checks cover row count and AUPRC. No curve was inferred from summary metrics or operating points.

Confusion matrices use exact counts from run records or the three validated score exports. Every panel labels its score threshold. At 0.5, the ensemble transformations have different score scales, so the matrices illustrate the recorded decision rules. Review-budget charts provide the equal-capacity comparison. The refined tuned LightGBM summary gives rounded metrics without counts or a matching score export.

![Precision–recall curves from validation score exports](figures/november/model_comparison/validation_precision_recall.png)

- Full-validation confusion matrices [page 1](figures/november/model_comparison/validation_confusions_1.png), [page 2](figures/november/model_comparison/validation_confusions_2.png), [page 3](figures/november/model_comparison/validation_confusions_3.png)
- [Ensemble judge-half confusion matrices](figures/november/model_comparison/ensemble_confusions.png)

## Sources and regeneration

The [machine-readable comparison CSV](figures/november/model_comparison/model_comparison_metrics.csv) records the cohort, split identifier, configuration, statistics, thresholds, dollar amounts, and source paths or registry line numbers. Blank fields mark unavailable values. Score-derived fields are identified separately and fill gaps in the recorded metrics. The explicit-encoding notebook records 27.46% recall at 1% review, while recomputing it from the exported scores yields 27.50%. The comparison retains the notebook result for that metric.

- XGBoost and MLP runs come from the [registry](../results/registry.jsonl), with [October tuning context](../results/xgboost_optuna_task8.json) and [operating points](../results/oct_analysis/operating_points.csv).
- Other full-validation runs come from the [linear and random forest report](../results/linear_rf_task17.json), [CatBoost baseline](../results/catboost_task20.json), [LightGBM baseline](../results/lightgbm_task18.json), [LightGBM tuning](../results/lightgbm_optuna_task10.json), [LightGBM notebook](../notebooks/baseline_lightgbm.ipynb), and [FT-Transformer report](../results/ft_transformer_task15.json). The judge-half data comes from the [ensemble report](../results/ensemble_task17.json).
- History metrics come from the [Task #10 result at commit 55127b5](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/blob/55127b504e789ca502497c5700502be4ba458b92/results/xgboost_history_nov_task10.json).

From the repository root with the project and its plotting dependencies installed, run:

```sh
python scripts/generate_model_comparison.py
```

The generator reads the Task #10 JSON from the checkout when present, or from the pinned commit through `git show`. If the JSON is unavailable, the runner warns and builds the remaining figures and metrics. To include history, either fetch the archived result with `git fetch origin orator/nov-task10-history-features` or download the archived JSON linked above and pass `--history path/to/export.json`. Neither option requires checking out or merging Task #10. Use `--out` to render to a separate directory. To reproduce the PR plot and score-derived metrics, save the three validation exports under the indicated names in `data/model_comparison_scores/` or pass their directory via `--scores-dir`. The score files remain outside version control.

| Local filename | Validation export |
|---|---|
| `lgbm_encoded.csv` | [Explicit-encoding predictions](https://drive.google.com/file/d/1cMhnsDkAUCLmxwZn8uMujbVMRUxD5G8h/view) |
| `lgbm_baseline.csv` | [Native baseline predictions](https://drive.google.com/file/d/1Ed2m6nGkZO3H9PqUCmLVokX2vhVxF7SN/view) |
| `lgbm_first.csv` | [First-pass tuning predictions](https://drive.google.com/file/d/135S2Z30OeJ8hTHv-2lf2OJgYygm3UaHm/view) |

For a new single-run full-validation score export, use its configuration ID from the comparison CSV as the filename. The loader checks its validation size and recorded AUPRC and verifies transaction IDs when available. New configurations can be added to the source adapters in `collect_runs`. Use a fresh output directory when running with a different set of optional score files.

## Pending figures

- Final-model and additional model PR curves require validation labels and saved per-row scores for those configurations. Final-model confusion and operating-point figures require approved thresholds and matching counts or scores.
- CatBoost tuning comparisons require a tuned result. Ensemble confirmation requires the team-approved evaluation and corresponding artifacts.
- Blind-test figures await authorized results from the sealed evaluation. The generator uses existing validation outputs only and does not train models or run inference.
