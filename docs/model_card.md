# Model Card: Online Payment Fraud Risk Model (Banking-1A)

Break Through Tech AI Studio, Fall 2026 · Host company: Mastercard · Last updated: December 1, 2026

## At a glance

| | |
|---|---|
| **Model** | Tuned XGBoost (gradient-boosted trees), seed 42, feature set `fe_v2` (445 features, 31 categorical) |
| **Task** | Rank online (card-not-present) payments by fraud risk so a review team with a fixed daily budget catches the most fraud dollars |
| **Operating rule** | Review about 1% of daily transactions, ranked by **expected loss** = calibrated fraud probability × (amount + $20 chargeback fee) |
| **Blind test** (days 152 to 181, scored once) | AUPRC **0.588**, ROC-AUC 0.911. Reviewing a fixed 1% of each day's transactions ranked by expected loss: **39.2% of fraud dollars caught**, **$183,543 net savings** over 30 days (placeholder costs), against 16.0% when ranking by probability. The frozen $107.74 threshold caught 44.1% while reviewing 1.12% of transactions |
| **Validation** (days 122 to 151) | AUPRC 0.680, ROC-AUC 0.936. At the 1% rule: 45.9% of fraud dollars caught, about $217k net savings |
| **Frozen artifact** | `xgboost_tuned.json`, SHA256 `580E2A20FBF0F79E0FF2CABC3D8AEAA7F67D4058F1015C4FDDB949659A6C73A8` (freeze record: #71) |

## Intended use

- **For:** prioritizing a human fraud-review queue for online card payments. The model ranks; analysts decide.
- **Output:** a fraud score, a calibrated fraud probability, an expected loss in dollars, a review flag under the operating rule, and up to three reason codes per transaction (`src/fraud/predict.py`, API in `src/fraud/api.py`, dashboard in `src/fraud/dashboard.py`).
- **Not for:** automatically declining payments without review, judging individual customers, or any use outside online card payments like those in the training data. It was built on one public dataset (IEEE-CIS, Vesta), not on Mastercard production data.

## Model details

| Item | Value |
|---|---|
| Algorithm | XGBoost, binary logistic, native categorical splits, `scale_pos_weight` 15.66 |
| Hyperparameters | Optuna TPE, 60 trials on a 150,000-row training sample (Mohit, Oct Task 8): `max_depth` 10, `min_child_weight` 0.919, `gamma` 0.0126, `subsample` 0.963, `colsample_bytree` 0.433, `colsample_bynode` 0.836, `reg_lambda` 18.61, `reg_alpha` 2.77, `max_cat_threshold` 17, learning rate 0.1 (`results/xgboost_optuna_task8.json`) |
| Training | All 420,066 training rows (days 0 to 121), early stopping on validation AUPRC. Score with boosting rounds 0 to 1640 only (best iteration 1640; the file stores 1,741 rounds) |
| Features (`fe_v2`) | All raw transaction and identity columns, plus training-only frequency counts for card, address, email and device fields, hour of day, amount cents and log amount, and D columns normalized against transaction time (`src/fraud/models/xgboost_baseline.py`) |
| Preprocessing | Rebuilt from the frozen training split with `fraud.predict.fit_xgboost_preprocessor`. Rebuilt features reproduce all 85,044 saved validation scores exactly |
| Calibration | One Platt calibrator fitted on full validation: slope 0.692, intercept 0.045 (`results/operating_policy_task16.json`) |
| Thresholds (frozen on validation) | Expected loss ≥ **$107.74** for the 1% budget; ≥ $22.83 for 5%. Probability ≥ 0.913 (1%) and ≥ 0.116 (5%) |
| Validation AUPRC | 0.6801 for this file. The same settings average 0.682 over seeds 42 to 44 |

**Why this model.** Boosted trees beat every other family on validation: LightGBM 0.668, CatBoost 0.659, MLP 0.536, FT-Transformer 0.471, random forest 0.453, logistic regression 0.383 AUPRC. A log-odds stack of XGBoost, LightGBM and CatBoost scored +0.021 AUPRC higher across 3 seeds, and saved about $6k more over 15 days at the 1% budget. But that saving was not statistically clear (the 95% bootstrap interval included zero in all 3 seeds), so under the rule set in advance the simpler single model was kept and the stack is the runner-up ([final_model_comparison.md](final_model_comparison.md)).

## Data

- **Source:** IEEE-CIS Fraud Detection (Vesta, via Kaggle): 590,540 labeled transactions over about 6 months, 3.5% fraud, 434 columns, most of them anonymized. Only 24% of transactions have an identity record.
- **Split:** frozen chronological split by day, id `chrono-v1-c3eab22dc2`: train days 0 to 121 (420,066 rows), validation 122 to 151 (85,044), blind test 152 to 182 (85,430). Every model is tested on transactions later than any it learned from.
- **Blind test month:** 85,430 transactions, 2,994 frauds (3.50%), $457,436 of fraud.

## Performance

**Blind test vs validation** (frozen model; [blind_test_results.md](blind_test_results.md)):

| Metric | Blind test | Validation |
|---|---|---|
| AUPRC | 0.588 | 0.680 |
| ROC-AUC | 0.911 | 0.936 |
| Fraud cases caught in the top 1% / 5% | 26.0% / 63.0% | 28.3% / 70.8% |
| 1% rule: fraud dollars caught | 44.1% | 45.9% |
| 1% rule: precision | 53.2% | 61.9% |
| 1% rule: share of transactions reviewed | 1.12% | 1.00% |
| 1% rule: net savings over 30 days | $207,240 | $217,447 |
| 5% rule: fraud dollars caught | 72.2% | 77.6% |

Ranking quality drops one month out (AUPRC 0.680 to 0.588), in line with the drift already visible within validation. The advantage of expected-loss ranking holds: at an equal 1% budget it caught 2.1 times the fraud dollars of probability ranking on validation (45.9% vs 21.7%) and 2.4 times on the blind test (39.2% vs 16.0%). On the blind test, that budget was a fixed 1% of each day's transactions, with $183,543 net savings over 30 days (placeholder costs). The frozen $107.74 threshold caught 44.1%, but it reviewed 1.12% of transactions rather than 1%. All four frozen thresholds, week by week, and the fixed-daily-count comparison are in [operating_points.md](operating_points.md).

## Explanations

Each flagged transaction gets up to three **reason codes** from TreeSHAP, grouped into analyst-readable families such as `LINKED_ACTIVITY` (C columns), `ACCOUNT_TIMING` (D columns), `DEVICE_BROWSER`, `TRANSACTION_AMOUNT`, `CARD_CHARACTERISTICS` and `VESTA_INDICATORS` ([shap_reason_codes.md](shap_reason_codes.md)). In October, link and activity counts drove 60% of the reasons flagged transactions were raised, and anonymized V features carried 24% of total model influence ([shap_attribution.md](shap_attribution.md)). Reason codes describe how the model used a family of inputs. They do not establish causes, and anonymized fields have no verified meaning.

## Robustness and fairness

The dataset has no demographic fields, so fairness is checked by transaction segment instead ([robustness_by_segment.md](robustness_by_segment.md)). On the blind test, recall at the frozen 5% threshold is 65.1% overall and 78% to 87% for transactions with identity data, desktop or mobile devices, and product codes C and R. It drops to about **44% for one group: product code W transactions without identity or device data** (66,743 of 85,430 blind-test transactions). That group also holds 73% of the fraud dollars the 1% rule misses. Ranking by expected loss deliberately trades small frauds for large ones: under the 1% rule, frauds under $25 are not caught.

## Leakage risks and how we controlled them

| Risk | Control |
|---|---|
| Training on the future | Chronological split by day, frozen as ID files in `splits/`. No shuffled cross-validation. A split check (PR #83) confirmed the frozen files match the day rule exactly and that every saved validation score file covers exactly the 85,044 validation rows |
| Encodings learning from validation or test | Frequency counts and category levels are fitted on training rows only. Unseen categories become missing |
| Label leakage through customer history | Customer-history features use past transactions only, with exclusive time windows and tests for timestamp ties and future changes (PR #84, leakage review in PR #85, [feature_log.md](feature_log.md)). They did not improve the model and are not in the final model |
| Tuning on the test set | Hyperparameters, model choice, calibrator and thresholds were all chosen on validation. The blind test stayed sealed until the final model was frozen |
| Peeking at the blind test | The serving policy was frozen and pushed (commit `e60f98c`) and the scoring script committed (`8c6bce5`) before the run. The script checks the model hash and validation parity before reading any test row, scores once, and refuses to run again |
| Same customers in train and test | Not fully controllable: customer IDs are not given, and a customer can appear in several periods. The time split means test transactions are always later than training ones |

One disclosure: before the frozen model was scored, a separate untuned baseline XGBoost was scored on the blind test for a robustness draft (PR #100). None of the frozen settings used its results.

## Limitations

- **Drift.** Performance falls over time: AUPRC 0.680 on validation, 0.607 on its later half, 0.588 on the blind test month. Fraud patterns and feature distributions change month to month ([drift_recheck_task20.md](drift_recheck_task20.md)).
- **One weak segment.** Product W transactions without identity or device data, the majority of traffic, get much lower recall.
- **Placeholder costs.** The $20 chargeback fee and $5 review cost await advisor sign-off (#68). They change dollar results, not the ranking.
- **Anonymized features.** Many inputs (V, C, D, M, id columns) have no public meaning, which limits explanations.
- **Validation is optimistic.** It was used for tuning, model choice and thresholds. The blind test is the honest estimate.
- **One public dataset.** Results on IEEE-CIS may not transfer to other merchants, regions or time periods without retraining.
- **Delayed labels.** Real chargebacks arrive weeks after the transaction, so live monitoring lags.

## Deployment considerations

- **Use a fixed daily review count.** A threshold frozen on validation drifted on the blind test: it flagged 1.12% instead of 1%, rising from 0.95% in week 1 to 1.30% in week 4. Ranking each day's transactions and reviewing a fixed count keeps analyst workload on budget ([operating_points.md](operating_points.md)).
- **Recalibrate monthly.** Refit the Platt calibrator, and recheck the thresholds, on the latest labeled month. Retrain the model when AUPRC on recent labeled data falls clearly below the blind-test level.
- **Monitor** weekly: realized review rate, precision and fraud dollars caught on labeled data, and feature drift (for example the PSI checks in the drift re-check).
- **Serve the exact artifact.** Verify the model file's SHA256, rebuild preprocessing from the frozen training split, and check validation parity before going live (`fraud.predict`, `scripts/score_blind_test.py` shows the checks). Use boosting rounds 0 to 1640.
- **Keep humans in the loop.** The model flags for review; it should not decline payments on its own.
- **Confirm costs and capacity** with the business (#68) before relying on the dollar figures.

## Future work

- Improve the weak segment: features or a separate model for product W transactions without identity data.
- Retrain on more recent data and measure how often retraining is needed.
- Blind-test the runner-up stack, after saving a LightGBM model file.
- A mixed review queue (mostly expected loss, partly probability) to catch more small card-testing frauds.
- With GPU time: numerical embeddings for deep models and sequence models over each customer's history.

## Provenance

| What | Where |
|---|---|
| Freeze record (model, hash, Drive location) | Issue #71 |
| Model selection | PR #98, [final_model_comparison.md](final_model_comparison.md) |
| Serving policy | `results/operating_policy_task16.json` (commit `e60f98c`) |
| Blind test | PR #101, `results/blind_test_task14.json`, [blind_test_results.md](blind_test_results.md) |
| Operating points, robustness | [operating_points.md](operating_points.md), [robustness_by_segment.md](robustness_by_segment.md) |
| Every run | `results/registry.jsonl` |
