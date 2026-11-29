# Past-only transaction history (November Task #10)

**IEEE-CIS evaluation is pending.** The canonical merged Parquet was unavailable locally and through the connected team Drive search. Paired validation metrics and the retention decision are pending. Synthetic runs exercise training and output generation using temporary result files.

## Implementation

The behavioral proxy combines `card1`, `addr1`, and `floor(TransactionDT / 86400 - D1)`, following candidate 3 in the entity-grouping notebook. This behavioral proxy can combine unrelated transactions or fragment one entity's activity. Task #10 uses the one-day anchor and three specified fields. The notebook's later candidate 4 used all six card fields, email, a two-day anchor bucket, and placeholders for some missing fields. Task #10 suppresses history when any of its three proxy components is unavailable, including a missing card value.

The eight features are previous transaction counts and amount sums over 1 hour, 24 hours, and 7 days, plus seconds since the previous transaction and current amount divided by the entity's mean amount across all earlier transactions. Windows include the exact lower boundary and exclude the current timestamp, including every tie. Known entities without earlier transactions start with zero counts and sums. Undefined gaps and ratios stay missing. Missing amounts count as transactions and are excluded from amount aggregates. A sort, binary searches, and prefix sums give O(n log n) time and O(n) space.

History uses transaction attributes from the frozen train and validation rows, with no fraud labels. Validation rows can use strictly earlier train and validation transactions. The experiment loads only the train and validation ID lists and filters the Parquet to those IDs before handing rows to feature engineering, training, early stopping, or evaluation. It imports the committed tuned settings as JSON and runs no tuning trials.

## Comparison and retention

In a Colab CPU runtime, open a copy of the repository that contains these changes. Run these lines in a notebook cell from the repository root with the canonical Parquet at the given path.

```python
!python -m pip install -e . "numpy>=1.26" "pandas>=2.2" "pyarrow>=15" "scikit-learn>=1.4" "xgboost>=2.1"
!python -m fraud.models.xgboost_history --data data/train_merged_v1.parquet
```

The runner refits `fe_v2` and `fe_v2_history` for seeds 42, 43, and 44 with October trial 32's tuned settings, a 5,000-round cap, and 100-round early stopping. Both variants use the same frozen rows and existing evaluation code. The split fingerprint covers the train and validation IDs.

The October registry records report AUPRC of 0.6823514862, 0.6816898982, and 0.6813355033 for seeds 42, 43, and 44 (mean 0.6817922959, sample SD 0.0005156736). The committed October refit code matches the frozen train and validation lists, the baseline feature transforms, tuned parameters, stopping rules, and average-precision calculation. The historical input file and library versions are unrecorded. The historical loader also allowed a raw-CSV merge, so the exact model input cannot be established from the registry. Use the October scores as a reference and refit both arms on the same Parquet in the same Colab runtime for the retention decision.

The runner appends six validation records to `results/registry.jsonl` and writes `results/xgboost_history_nov_task10.json` with per-seed AUPRC, per-seed and mean AUPRC gains, and per-variant means and sample standard deviations for AUPRC, ROC-AUC, recall at 1% and 5% review, and KS. New registry records also include the input filename, library versions, and stopping configuration. The history variant qualifies for final model consideration only if its absolute AUPRC gain is at least 0.01 in each paired seed. The shared model replacement criteria also consider recall at 1% review.

## Verification

The focused suite passed 23 tests, including the six synthetic refits, registry output, and the per-seed retention rule. The feature builder processed 505,110 synthetic rows in 6.91 seconds on the development machine.
