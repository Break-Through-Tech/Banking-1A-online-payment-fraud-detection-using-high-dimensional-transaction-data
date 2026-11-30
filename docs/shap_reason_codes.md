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

Example JSON row for the API or dashboard.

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

The final model is pending. After selection, load the chosen booster and fitted preprocessing, confirm the serving iteration range and feature mapping, and verify on eligible validation rows that SHAP plus bias matches the served raw margin. Regenerate model-labeled feature and family tables and plots, and refresh example reason payloads from that model. If the final model is an ensemble or uses a different model family, establish an attribution method for the score actually served before claiming these reasons explain it.
