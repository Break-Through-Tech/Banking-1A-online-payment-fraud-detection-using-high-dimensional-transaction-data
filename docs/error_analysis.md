# Missed fraud and false positives

November Task #18 ([issue #50](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/issues/50))

## Preliminary validation findings

These results describe two archived operating points. Each model used its own review rule.

| Model and validation decision | Missed fraud | Fraud dollars missed | Share of fraud dollars missed | Legitimate transactions flagged | Legitimate value flagged |
|---|---:|---:|---:|---:|---:|
| October tuned XGBoost, top 5% by score | 837 / 2,884 | $134,801.40 | 29.31% | See separate October operating-point export below | — |
| Native LightGBM baseline, score ≥ 0.5 | 1,520 / 2,884 | $272,047.32 | 59.16% | 250 / 82,160 (0.304%) | $25,817.31 |

### October tuned XGBoost

The missed-versus-caught artifact covers validation days 122–151. It reports 2,047 caught frauds worth $325,044.03, and 837 missed frauds worth $134,801.40. About **73.2%** of missed frauds lacked an identity record, versus **41.4%** of caught frauds. Product W was the most common product among missed frauds, while product C was the most common among caught frauds. The archive records only the dominant product in each group, so it cannot establish an exact product W share or product-specific miss rate. [October missed-versus-caught archive](../results/oct_analysis/missed_vs_caught.csv) · [October SHAP report](shap_attribution.md)

The separate October operating-point export reports 2,205 legitimate flags at the 5% calibrated-score review budget, an FPR of **2.684%**. This is 4,253 flags minus 2,048 caught frauds, divided by 82,160 legitimate transactions. Its fraud counts differ by one from the missed-versus-caught export. The report keeps those sources separate. Legitimate transaction value and segment counts for those flagged rows are unavailable. [October operating points](../results/oct_analysis/operating_points.csv) · [Cohort sizes](../results/oct_analysis/summary.json)

![October tuned XGBoost fraud dollars caught and missed](figures/november/error_analysis/october_xgboost/fraud_dollars_caught_vs_missed.png)

![October tuned XGBoost identity availability for caught and missed frauds](figures/november/error_analysis/october_xgboost/identity_caught_vs_missed.png)

### Native LightGBM baseline

The saved export contains the 85,044 frozen validation IDs, their truth labels, amounts, and model scores. Its average precision reproduces the recorded **0.662055**. The recorded 0.5 cutoff caught 1,364 frauds worth **$187,798.11** and missed 1,520 worth **$272,047.32**. The $25–under-$100 band accounted for **110 of 250** false positives (44.0%). The under-$25 band had the highest FPR, **1.25%** (72 of 5,755 legitimate transactions). The $250–under-$500 band had the highest miss rate, **66.8%** (161 of 241 frauds). [Native validation score export](https://drive.google.com/file/d/1Ed2m6nGkZO3H9PqUCmLVokX2vhVxF7SN/view) · [Notebook and cutoff](../notebooks/baseline_lightgbm.ipynb) · [Baseline results](../results/lightgbm_task18.json)

![LightGBM validation fraud dollars caught and missed](figures/november/error_analysis/lightgbm_baseline/fraud_dollars_caught_vs_missed.png)

![LightGBM validation error rates by amount band](figures/november/error_analysis/lightgbm_baseline/errors_by_amount_band.png)

The [October](figures/november/error_analysis/october_xgboost/) and [LightGBM](figures/november/error_analysis/lightgbm_baseline/) figure directories include machine-readable summary tables. The LightGBM export has no product, card, device, identity, or timestamp fields. Its amount breakdown is the only row-level segment breakdown supported by that file.

## Method and metric definitions

The analyzer joins predictions and any saved decisions to the transaction cohort by `TransactionID`. Inputs must have unique, present IDs and identical ID sets. The transaction file supplies `isFraud` and `TransactionAmt`. Review decisions come from an explicit score threshold (inclusive) or saved flags (0/1 or Boolean). Saved flags preserve the original ranking rule, budget, and tie handling when those determine which transactions were reviewed.

- **Miss rate** is missed frauds divided by actual frauds in the cohort or segment.
- **Fraud dollars missed** is the sum of missed fraud amounts. The dollar miss share divides that by all fraud transaction amounts.
- **False positive rate** is flagged legitimate transactions divided by actual legitimate transactions in the cohort or segment.
- **Legitimate value flagged** is the sum of those transactions’ amounts. It measures the value routed to review.
- **Share of false positives** is a segment group's false positives divided by all false positives. Use it to identify common characteristics. Compare it with the segment FPR and size to distinguish common groups from high-error-rate groups.

The tool reports product, card network, card type, device type, identity availability, hour, and amount bands when the inputs support them. Hour is `floor(TransactionDT / 3600) % 24`, using the dataset’s relative clock. Amount bands are left-inclusive at 0, 25, 100, 250, and 500. Null segment values appear as `(missing)` and remain distinct from known absence of an identity record. The caught-versus-missed profile uses known product and identity denominators and reports both denominators.

Segment counts and amounts remain visible for small groups. Rates with fewer than 20 observations of the relevant class are blank by default. Set `--min-support` to change that threshold. Zero-denominator rates are blank. Segment comparisons overlap and are descriptive.

## Run the analysis

Run from the repository root with the project dependencies installed. Supply approved validation-only inputs.

```sh
python scripts/analyze_prediction_errors.py --transactions path/to/validation.parquet --predictions path/to/scores.csv --decisions path/to/flags.csv --validation-ids splits/valid_ids.csv --period "Selected model | validation days 122-151" --out reports/error_analysis
```

Use `--threshold NUMBER` in place of `--decisions` when a fixed score cutoff was used. Customize columns with `--score-col` and `--flag-col`. The optional `--validation-ids` checks that each transaction is in an explicit validation allowlist. The script opens only the paths supplied. The highest-value missed-fraud table contains transaction IDs, so use an ignored output directory for row-level diagnostics, or set `--top-n 0` for an aggregate-only export. Use a fresh output directory when changing options.

Reproduce the October figures and aggregate tables from the repository archive.

```sh
python scripts/analyze_prediction_errors.py --october-archive results/oct_analysis --out docs/figures/november/error_analysis/october_xgboost
```

Download the linked native LightGBM score export to `data/model_comparison_scores/lgbm_baseline.csv`. The same CSV supplies transaction details and prediction scores.

```sh
python scripts/analyze_prediction_errors.py --transactions data/model_comparison_scores/lgbm_baseline.csv --predictions data/model_comparison_scores/lgbm_baseline.csv --threshold 0.5 --validation-ids splits/valid_ids.csv --period "Native LightGBM baseline - validation days 122-151" --top-n 0 --out docs/figures/november/error_analysis/lightgbm_baseline
```

## Pending final-model analysis

The final analysis needs the selected model's saved validation predictions, the approved cutoff or recorded review decisions, and ID-aligned transaction features for the full segment breakdown. Product W and identity availability should be checked again using the same decision rule for caught fraud, missed fraud, and false positives. The sealed blind partition was untouched. Blind-test error analysis remains pending the authorized final evaluation.
