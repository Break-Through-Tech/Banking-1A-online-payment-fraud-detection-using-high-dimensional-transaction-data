# SHAP reason codes

November Task #17 ([issue #75](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/issues/75))

## Analyst reason codes

Each code describes a group of model inputs that raised the score. The codes stay stable across requests. The October analysis uses its original display families. The analyst mapping separates device/browser fields from other identity fields.

| Code | Feature mapping | Analyst description |
|---|---|---|
| `LINKED_ACTIVITY` | C columns | Patterns in linkage or activity counts raised the model's risk score. |
| `ACCOUNT_TIMING` | D columns, including normalized D features | Timing patterns associated with card or account activity raised the model's risk score. |
| `DEVICE_BROWSER` | Device fields and identity fields 30, 31 and 33, with optional frequency derivatives | Device or browser characteristics raised the model's risk score. |
| `TRANSACTION_AMOUNT` | Transaction amount and `amt_*` features | Transaction amount characteristics raised the model's risk score. |
| `CARD_CHARACTERISTICS` | Card fields and their frequency counts | Card-related characteristics raised the model's risk score. |
| `ADDRESS_CHARACTERISTICS` | Address fields, their frequency counts, and distance fields | Address-related characteristics raised the model's risk score. |
| `EMAIL_CHARACTERISTICS` | Email domain fields and their frequency counts | Email-related characteristics raised the model's risk score. |
| `PRODUCT_CHANNEL` | `ProductCD` | Product or channel characteristics raised the model's risk score. |
| `IDENTITY_INFORMATION` | `has_identity` and remaining numbered identity fields | Identity-related information or its availability raised the model's risk score. |
| `MATCH_CHECKS` | M columns | Match-check signals raised the model's risk score. |
| `TIME_OF_DAY` | `hour` | The transaction's time of day raised the model's risk score. |
| `VESTA_INDICATORS` | V columns | Anonymized Vesta indicators raised the model's risk score. |
| `UNKNOWN_FEATURES` | Model features outside the mapped families | Features without an analyst mapping raised the model's risk score. |

## Prediction API and Streamlit

Call the helpers with the fitted binary XGBoost booster and the exact model-ready pandas batch used for scoring. Reuse the training feature order, categorical dtypes and levels, and fitted preprocessing. Keep the transaction IDs alongside the rows for response assembly.

```python
import xgboost as xgb

from fraud.explain import prediction_iteration_range, reason_codes, shap_values

rounds = prediction_iteration_range(booster)
matrix = xgb.DMatrix(X, enable_categorical=True)
scores = booster.predict(matrix, iteration_range=rounds)
contributions = shap_values(booster, X, iteration_range=rounds)
reasons_by_row = reason_codes(contributions)

response = [
    {"score": float(score), "reasons": reasons}
    for score, reasons in zip(scores, reasons_by_row, strict=True)
]
```

- `prediction_iteration_range(booster)` returns a half-open boosting-round range. The default uses `best_iteration + 1` when present and all trained rounds otherwise. If the API serves a different range, pass that exact range to both prediction and SHAP.
- `shap_values(booster, X, batch=5000, *, iteration_range=None)` returns one row per transaction and one column per input feature plus the reserved `bias` column.
- `reason_codes(shap, k=3)` returns one list per input row, preserving row order even if index labels repeat. It sums signed contributions within each code, drops bias and non-positive totals, and ranks by decreasing contribution. Ties sort by code. Each reason contains `code`, `description` and `shap_contribution`. A transaction can have zero to three reasons. `reason_code_for_feature(feature)` exposes the mapping separately.

Illustrative JSON row for the API or dashboard.

```json
{
  "score": 0.71,
  "reasons": [
    {
      "code": "TRANSACTION_AMOUNT",
      "description": "Transaction amount characteristics raised the model's risk score.",
      "shap_contribution": 0.43
    }
  ]
}
```

Streamlit can render the descriptions in rank order and show each contribution with a log-odds label. The contribution is in raw model log-odds. For binary logistic XGBoost, the full feature sum plus bias reconstructs the margin. The top positive reasons omit opposing contributions and generally do not reconstruct the score. A calibrated probability or expected-loss ranking may differ from this model score.

Codes describe how the model used a family of inputs. They cannot establish causality, exact meanings for anonymized C, D, M, V or identity fields, a verified customer relationship, or a particular event such as a new card or unusually high purchase for a person. Correlated inputs may share attribution.

## Global importance

`global_importance(shap)` computes per-feature mean absolute SHAP. `family_importance(feature_importance)` sums those feature shares within the existing October display families. Global family importance measures magnitude across a cohort. Local reason codes use signed totals within the analyst taxonomy for one transaction.

```python
from fraud.explain import family_importance, global_importance
from fraud.plots import plot_shap_importance

features = global_importance(contributions)
families = family_importance(features)
feature_fig = plot_shap_importance(
    features, level="feature", model_label=model_label, top_n=15
)
family_fig = plot_shap_importance(
    families, level="family", model_label=model_label
)
```

Pass the returned Matplotlib figures to `st.pyplot` or save them. The plot helper accepts the archived CSVs with `pd.read_csv(path, index_col=0)` and uses their `share` column.

- **October tuned XGBoost, validation, feature importance** [plot](figures/october/shap_top_features.png), [CSV](../results/oct_analysis/shap_global_importance.csv)
- **October tuned XGBoost, validation, family importance** [plot](figures/october/shap_families.png), [CSV](../results/oct_analysis/shap_family_importance.csv)

## Frozen final model

The final model is the November 3 tuned XGBoost refit, seed 42, with `fe_v2`. The downloaded booster matched SHA256 `580E2A20FBF0F79E0FF2CABC3D8AEAA7F67D4058F1015C4FDDB949659A6C73A8` and loaded in XGBoost 3.4.1 with 445 features, 31 categorical features, 1,741 stored rounds, and best iteration 1640. Prediction and explanation use the half-open range `(0, 1641)`. The matching file hash ties the artifact to the seed recorded in the freeze decision. [Model freeze in issue #71](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/issues/71)

| Quantity | Meaning |
|---|---|
| Raw XGBoost score | Sigmoid of the raw model margin. The published reason-code example illustrates this score before calibration. |
| SHAP contribution | Signed change in raw-margin log-odds. Exact TreeSHAP contributions plus bias reconstruct the raw margin for the scoring range. |
| Calibrated probability | A separate mapping from score to estimated fraud probability. Task #74 owns fitting and validating the serving calibrator. |
| Expected-loss ranking | The business rule ranks by calibrated probability times the applicable loss amount. Task #74 owns calibration and the final threshold. |

### Validation-only reproduction

Run the dedicated script with an authorized train/validation-only Parquet using the original merged-data schema, plus the archived November 3 seed-42 score file. The runner verifies only the frozen train and validation manifests. It filters rows by those IDs, fits frequency counts and categorical levels on training rows, and checks the resulting validation feature names, order and categorical types against the booster.

The preprocessing compatibility check fingerprints `add_features_v2`, `prepare_features`, their local helpers and their runtime constants. Task #10's baseline has identical preprocessing to the pinned `48d7595` source. The reviewed #88 refactor is also accepted. It produced identical feature values, dtypes, category levels and column order on a synthetic train/validation comparison, and Leo reported exact parity with the frozen scores. The summary records the actual module Git blob, the algorithm SHA256, the reference commit, the compatibility evidence and the NumPy/pandas versions. Changes to the tracked preprocessing code or constants require a new review before the runner accepts them. The separate full-cohort prediction parity check still applies. [Serving refactor in PR #88](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/pull/88)

```powershell
python scripts/analyze_final_xgboost_shap.py --model data/xgboost_tuned.json
python scripts/analyze_final_xgboost_shap.py --model data/xgboost_tuned.json --data data/train_valid.parquet --reference data/seed42_valid_scores.parquet --out reports/final_xgboost_shap
```

The score Parquet needs `TransactionID` and `score` columns. The original November 3 `valid_scores.npy` is also accepted with `--npy-id-order` after confirming its provenance and documented ascending TransactionID order. All 85,044 validation scores are compared with absolute tolerance `1e-6`. The full validation cohort is the default for exact TreeSHAP. For a shorter run, `--sample-size 2048` selects a deterministic uniform sample without replacement (seed 42) for SHAP only. `--batch-size` controls explanation and score batch size. Additivity uses absolute tolerance `1e-4` in log-odds.

A successful run produces feature and family importance CSVs, a top-15 feature PNG, a family PNG, three de-identified reason examples without scores or transaction IDs, and a verification summary recording coverage, sampling, prediction parity, AUPRC and maximum raw-margin additivity error. The output directory must be new. Keep the booster, private input data, per-row score files and fitted preprocessing outside Git.

Issue #71 reports validation AUPRC about **0.6801** and exact score parity from Leo's original check. The local check verified the downloaded booster checksum and metadata. Local prediction parity, final-model SHAP additivity and final figures remain pending availability of the matching archived score vector and an authorized train/validation extract. The plots above are the historical October artifacts.
