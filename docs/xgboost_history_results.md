# Past-only transaction history (November Task #10)

**Decision.** Exclude the history features from final model consideration. Mean validation AUPRC declined by 0.004112, and none of the three seeds reached the required 0.01 absolute gain. This result does not justify the optional GRU experiment (November Task #22).

## Implementation

The behavioral proxy combines `card1`, `addr1`, and `floor(TransactionDT / 86400 - D1)`, following candidate 3 in the entity-grouping notebook. This behavioral proxy can combine unrelated transactions or fragment one entity's activity. Task #10 uses the one-day anchor and three specified fields. The notebook's later candidate 4 used all six card fields, email, a two-day anchor bucket, and placeholders for some missing fields. Task #10 suppresses history when any of its three proxy components is unavailable, including a missing card value.

The eight features are previous transaction counts and amount sums over 1 hour, 24 hours, and 7 days, plus seconds since the previous transaction and current amount divided by the entity's mean amount across all earlier transactions. Windows include the exact lower boundary and exclude the current timestamp, including every tie. Known entities without earlier transactions start with zero counts and sums. Undefined gaps and ratios stay missing. Missing amounts count as transactions and are excluded from amount aggregates. A sort, binary searches, and prefix sums give O(n log n) time and O(n) space.

History uses transaction attributes from the frozen train and validation rows, with no fraud labels. Validation rows can use strictly earlier train and validation transactions. The experiment loads only the train and validation ID lists and filters the Parquet to those IDs before handing rows to feature engineering, training, early stopping, or evaluation. It imports the committed tuned settings as JSON and runs no tuning trials.

## Validation results

Both variants used the same frozen training (420,066 rows) and validation (85,044 rows) partitions, October trial 32 hyperparameters, seeds 42–44, a 5,000-round cap, and 100-round early stopping. Training ran on a Tesla T4 GPU in Google Colab. The export records `device=cuda` for all six runs. The committed module defaults to CPU, so reproducing the Colab configuration requires passing the same CUDA override to both arms. The blind test remained untouched.

| Seed | Tuned XGBoost (`fe_v2`) | With history (`fe_v2_history`) | AUPRC change |
|---|---:|---:|---:|
| 42 | 0.664571 | 0.655178 | −0.009393 |
| 43 | 0.672610 | 0.666438 | −0.006172 |
| 44 | 0.666517 | 0.669747 | +0.003229 |
| Mean | 0.667899 | 0.663788 | −0.004112 |
| Sample SD | 0.004194 | 0.007637 | |

The October tuned mean validation AUPRC was 0.681792 (sample SD 0.000516). The November no-history mean was 0.667899, a difference of −0.013893. The November runs explicitly used CUDA on a Tesla T4 GPU in Google Colab with XGBoost 3.4.1. The October registry does not specify CUDA. Hardware and software-version differences are plausible contributors, but the exact cause has not been established through controlled experimentation. The history-feature retention decision uses the paired November experiments run under the same configuration.

November's recorded fingerprint, `chrono-v1-train-valid-cbb04ed04d`, intentionally hashes only the frozen training and validation ID manifests. The October fingerprint, `chrono-v1-c3eab22dc2`, covers the full chronological split definition, including the sealed test manifest. The fingerprints have different scopes. The November experiment kept the sealed test manifest outside its fingerprint and evaluation.

The Colab export is in [xgboost_history_nov_task10.json](../results/xgboost_history_nov_task10.json). The six validation records are also in [registry.jsonl](../results/registry.jsonl).

## Verification

The focused suite passed 23 tests, including the six synthetic refits, registry output, and the per-seed retention rule. The feature builder processed 505,110 synthetic rows in 6.91 seconds on the development machine.
