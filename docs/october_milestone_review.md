# October Milestone Review and November Handoff: DRAFT

Task #23 · Draft by Mohit for the whole team · Status as of October 20, 2026 · Model rows for CatBoost, LR/RF, FT-Transformer and the ensemble filled November 30 from `results/` on `main` (tuned CatBoost from PR #94) · Task-status rows for tasks 1–2, 13, 16, 20 and 22 filled December 1 from merged PRs

> **Draft.** Sections marked _owner to fill_ need results from the task owner before the October 31 review. Numbers here come from `results/` on `main`. Everything is on the frozen validation split (`chrono-v1-c3eab22dc2`); the blind test is still sealed.

## 1. Where the models stand

| Model | Task | Owner | Validation AUPRC | Fraud caught, top 5% | Status |
|---|---|---|---|---|---|
| **XGBoost, tuned** | #8 | Mohit | **0.682 ± 0.001** (3 seeds) | **71.2%** | Done |
| LightGBM, tuned | #10 | Orator | 0.668 | 69.8% | Done (PR #38) |
| XGBoost, fe_v2 (Sept #19) | | Mohit | 0.664 | 69.8% | Done |
| LightGBM, native categorical | #4 | Orator | 0.662 | 69.3% | Done (PR #36) |
| CatBoost | #3 / #11 | Faizah | **0.6585 ± 0.0023** tuned (3 seeds). Baseline 0.626 (seed 42) | 68.4% tuned, 66.5% baseline | Baseline done by Leo. Tuned in Nov Task 8 (#48, PR #94) |
| Logistic regression / random forest | #5 / #12 | Refilwe | LR 0.383, RF 0.453 (seed 42) | LR 47.2%, RF 52.9% | Done by Leo (PR #60) |
| **MLP (focal loss)** | #14 | Mohit | **0.536 ± 0.008** (3 seeds) | 60.1% | Done |
| FT-Transformer (or TabNet) | #15 | Orator | 0.471 (seed 42) | 54.0% | Done (PR #58) |
| Ensemble / stacking | #17 | Leo | 0.620 log-odds stack vs 0.607 tuned XGBoost (one seed)\* | 67.2% vs 65.8%\* | Done (PR #62). 3-seed check is Nov Task 12 (#70) |

\* Ensemble numbers are on validation days 137 to 151 only (41,348 rows), because the stacker was fitted on days 122 to 136. Compare them with each other, not with the full-validation numbers above (`results/ensemble_task17.json`).

Random guessing scores 0.034. At the 1% review rate every tree model catches about 28% of fraud, which is close to the 29.5% ceiling (851 reviews, 2,884 frauds).

**Proposed strongest configuration (to confirm at the review):** tuned XGBoost on fe_v2 features, ranked by expected loss at a 1% daily review budget. It catches 48% of fraud dollars with 28 reviews a day and 65% precision, and saves an estimated $226k over 30 days under our placeholder costs. Revisit if the ensemble (#17) or CatBoost (#11) beats 0.682 by at least 0.01 AUPRC across 3 seeds.

## 2. What we learned in October

1. **Tuning helped XGBoost by +0.018 AUPRC**, with deeper trees, much stronger L2/L1 regularization, fewer categories per split and about half the full class weight (`docs/xgboost_tuning_results.md`).
2. **Deep learning trails the trees**, as the literature predicted (`docs/dl_literature_review.md`). The MLP is 0.146 AUPRC behind and adds only 0.002 in a blend. Focal loss beat weighted cross-entropy.
3. **How we rank matters as much as the model.** At the same 28 reviews a day, ranking by expected loss instead of probability more than doubles fraud dollars caught, from 21% to 48% (`docs/threshold_calibration.md`).
4. **Alerts are driven by velocity.** Counts linking cards, addresses and accounts (the C columns) are 60% of the top reasons for flagged transactions. Anonymized V columns carry 24% of total model influence, the main limit on explainability (`docs/shap_attribution.md`).
5. **Missed fraud is mostly product W with no identity data** (27% have identity vs 59% of caught fraud). Customer-history features are the obvious next step.
6. **Performance drifts within one month.** Fraud dollars caught at 5% fall from 83% to 71% between the first and second half of validation.

## 3. Task status

| # | Task | Owner | Status | Notes |
|---|---|---|---|---|
| 1, 2 | Sept carry-overs: encoding findings, distribution shift | Faizah | Covered by other tasks | Faizah withdrew in late October. Encoding: native categorical LightGBM (0.662) beat explicit encoding (0.634), see task 7 below (#47). Distribution shift: covered by the drift re-check (task 20 below, PR #95) |
| 3, 11, 21 | CatBoost baseline, tuning, rare-category pass | Faizah | Baseline and tuning done | Baseline 0.626 by Leo (`results/catboost_task20.json`). Tuned in Nov Task 8 (#48, Leo, PR #94): 0.6585 ± 0.0023 over 3 seeds (`docs/catboost_tuning_results.md`). Rare-category pass (#21) not confirmed |
| 4, 10 | LightGBM baseline and tuning | Orator | Done | Merged in PRs #36 and #38; tuned 0.668 |
| 5, 12 | Logistic regression / random forest | Refilwe | Done | LR 0.383, RF 0.453, by Leo in PR #60 (`results/linear_rf_task17.json`) |
| 6 | October issues on the board | Leo | Done | |
| 7 | Refresh canonical Parquet | Leo | Closed, no refresh needed | Native categorical LightGBM (0.662) beat explicit encoding (0.634), and encoders fit on train rows belong in `src/fraud`, not the Parquet. `train_merged_v1.parquet` stays canonical (#47) |
| **8** | **XGBoost tuning** | **Mohit** | **Done** | 60 trials, 3-seed refit |
| **9** | **DL literature refresh** | **Mohit** | **Done** | MLP first, FT-Transformer second, no SAINT |
| 13 | Baseline error analysis | Emily | Done by Orator (validation) and Leo (blind test) | Validation, PR #91 (`docs/error_analysis.md`): October tuned XGBoost at the top 5% missed 837 of 2,884 frauds, 29.3% of fraud dollars. Final model on the blind test, PR #101 (`docs/robustness_by_segment.md`): product W transactions without identity data hold 73% of the fraud dollars the 1% policy misses |
| **14** | **MLP baseline** | **Mohit** | **Done** | Below the bar; GPU numerical embeddings are next |
| 15 | Second DL model | Orator | Done | FT-Transformer 0.471 (seed 42), PR #58 (`docs/ft_transformer_results.md`) |
| 16 | Customer temporal features | Emily | Done by Orator, not kept | Nov Task 10, PR #84 (`docs/xgboost_history_results.md`): past-only history features changed mean validation AUPRC by −0.004 (0.6638 vs 0.6679, 3 seeds), below the 0.01 bar, so they are excluded and the optional GRU (Nov Task 22) was not pursued |
| 17 | Ensemble / stacking | Leo | Done | Log-odds stack 0.620 vs 0.607 for tuned XGBoost on days 137 to 151, PR #62 (`results/ensemble_task17.json`). 3-seed check is Nov Task 12 (#70) |
| **18** | **SHAP attribution** | **Mohit** | **Done** | |
| **19** | **Threshold calibration** | **Mohit** | **Done** | |
| 20 | Drift re-check | Refilwe | Done | PR #95 (`docs/drift_recheck_task20.md`): several features shift strongly over time (largest PSI: id_31 2.57, id_13 2.31), and fraud dollars caught at 5% by expected loss fall from 83% to 71% between the two validation halves. The blind test confirmed the drift: AUPRC 0.588 vs 0.680 on validation (PR #101) |
| 22 | Comparison dashboard figure | Emily | Done by Orator | PR #87 (`docs/model_comparison.md`): validation AUPRC, review-budget recall, dollar capture, PR curves and confusion matrices for every model, plus the ensemble's held-out period |
| 23 | This review | All | Draft | |

Dependency built along the way: the frozen split files (`splits/`, Sept #6) weren't on main, so this branch adds them with `fraud.split`. They use the same day rule as the derived split everyone has been using. Leonel and Nicholas, please review.

## 4. Proposed November scope

1. **Final model selection on the blind test**, scored once: tuned XGBoost, the best LightGBM/CatBoost, and the ensemble if it qualifies.
2. **Robustness:** performance by week and by segment (ProductCD, card type, has_identity), building on #20 and the within-month drop above.
3. **Customer-history features** (#16) in the final model if they add at least 0.01 AUPRC, using past transactions only.
4. **Explainability for the prototype:** reason codes from SHAP families ("many linked cards/accounts", "new or dormant card", "unusual device").
5. **Prototype:** a small API or dashboard that returns the fraud score, expected loss and top three reasons for a transaction.
6. **Optional:** a sequence model over each customer's earlier transactions, only if #16 shows history helps.
7. **Advisor sign-off** on the cost and capacity assumptions (1% / 5% review rates, $20 chargeback, $5 review).

## 5. Open questions for the Challenge Advisor

1. Should the operating rule maximize fraud dollars (expected-loss ranking) or fraud cases (probability ranking)?
2. Is 28 reviews a day (1%) the right capacity for the scenario, or should we plan for 5%?
3. Is it acceptable that 24% of model influence comes from anonymized V features, or should the prototype prefer a model built on describable features?
