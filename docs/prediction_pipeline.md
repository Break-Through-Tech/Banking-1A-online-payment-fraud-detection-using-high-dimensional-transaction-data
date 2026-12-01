# Prediction pipeline

November Task #15 ([issue #73](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/issues/73))

## Architecture

`fraud.predict` separates frozen preprocessing, the model backend, and the operating policy. The XGBoost backend supports the project's binary logistic tree models with `fe_v2` or `raw_all_v1`. It computes scores and [Task #17 SHAP reasons](shap_reason_codes.md) on the same boosting-round range. The result contract is shared by the future prediction API (Task #21) and dashboard (Task #23).

The preprocessor reuses the training transformations for frequency counts, date and amount features, D normalization, and categorical encoding. It uses the exported numeric schema and preserves the fitted feature order. Input batches are transformed independently, so one request cannot alter another request's category or frequency mappings.

Serving accepts `raw_all_v1` and `fe_v2`. It rejects `fe_v2_history` when fitting preprocessing or loading an artifact. Task #10's history features require earlier transactions and were rejected for the final model.

## Input and output

Pass a pandas DataFrame, including for a single transaction. Use the raw merged transaction and identity columns named by `preprocessing.raw_columns` in the manifest, plus `TransactionID` and `TransactionAmt`.

- `TransactionID` is a nonempty string or integer. `TransactionAmt` must be finite and nonnegative and use the currency units of the approved fee. Numeric strings are accepted.
- Missing required columns raise a validation error. Represent missing optional values within required columns as nulls. `fe_v2` requires a present, numeric `TransactionDT` in the same seconds scale as training.
- An unseen categorical value becomes missing in the XGBoost matrix. Its associated frequency count is zero when that map exists. A missing categorical value keeps a missing frequency count. Extra columns, including labels, have no effect. Raw columns may arrive in any order.
- An empty DataFrame passed to a configured predictor returns an empty list. Output rows follow input order, including duplicate DataFrame index labels.

Illustrative response with an unconfigured decision policy. The values illustrate the schema.

```json
[
  {
    "TransactionID": 1234,
    "fraud_score": 0.72,
    "fraud_probability": null,
    "expected_loss": null,
    "flagged": null,
    "reasons": [
      {
        "code": "CARD_CHARACTERISTICS",
        "description": "Card-related characteristics raised the model's risk score.",
        "shap_contribution": 0.14
      }
    ],
    "model_id": "candidate-version",
    "mode": "model",
    "policy_status": "unconfigured",
    "ranking_rule": null,
    "operating_threshold": null
  }
]
```

The raw `fraud_score` is the XGBoost logistic output. `fraud_probability` is populated only with an exported Platt calibrator. There is no fallback from calibrated probability to raw score. Expected loss is calibrated probability × (transaction amount + chargeback fee). It requires both calibration and an explicit chargeback fee. Review cost is recorded separately for policy provenance and is outside the per-transaction loss formula.

An explicit `OperatingPolicy` specifies a fixed cutoff and one ranking rule, `score`, `probability`, or `expected_loss`. A transaction is flagged when the corresponding value is at least the cutoff. Missing policy yields a null flag, which callers should display as “decision unavailable.” A fixed threshold does not enforce a fixed batch review quota. Policy status is `provisional` or `final` only when the bundle explicitly sets it. The infrastructure installs no default decision threshold, calibrator, or costs.

## Export and load

After the team selects a fitted model, rebuild or retrieve the exact preprocessing used for its fit. Use only the original training rows if the preprocessing must be captured again. This step does not fit the booster. Supply a calibrator already fitted for this model, as well as separately approved costs and policy when available.

```python
from fraud.predict import (
    CostConfig, OperatingPolicy, PlattCalibration,
    fit_xgboost_preprocessor, load_predictor, save_xgboost_artifact,
)

preprocessing = fit_xgboost_preprocessor(original_train_frame, feature_set="fe_v2")
save_xgboost_artifact(
    "models/serving/candidate-v1",
    fitted_booster,
    preprocessing,
    model_id=model_version,
    split_id=training_split_id,
    calibration=PlattCalibration(slope=fitted_slope, intercept=fitted_intercept),
    costs=CostConfig(chargeback_fee=confirmed_chargeback_fee, review_cost=confirmed_review_cost),
    policy=OperatingPolicy(status="provisional", ranking="expected_loss", threshold=validation_cutoff),
    metadata={"role": "candidate"},
)
predictor = load_predictor("models/serving/candidate-v1")
batch_response = predictor.score(merged_transactions)
single_response = predictor.score(merged_transactions.iloc[:1])
```

The example uses application-supplied settings. Omit calibration, costs, or policy when unavailable, keeping dependent output fields null. The October cross-fitted calibration routine creates validation estimates from two fits. Those estimates are not a single deployable calibrator. Export the fitted coefficients for the chosen serving calibrator and verify them on the approved evaluation cohort. Keep the export directory private and outside Git, for example under the ignored `models/` directory.

| File | Content |
|---|---|
| `model.ubj` | Native XGBoost booster saved without refitting. |
| `manifest.json` | Schema and backend versions, booster SHA-256, model identity and split ID, export library version, boosting range, preprocessing feature names and ordering, raw numeric types, categorical levels, training frequency maps, calibration, costs, and operating policy. |

`save_xgboost_artifact` publishes a new bundle directory. `load_predictor` rejects missing files, checksum failures, incompatible configurations, and booster feature order or categorical-type mismatches. Use a trusted bundle and a compatible XGBoost runtime. A checksum verifies file consistency within the bundle.

API and dashboard callers should load once at startup and call `predictor.score(df)` per request. For scripts, `score(df, artifact_dir=path)` loads a bundle for the call. With `FRAUD_MODEL_DIR` set, `score(df)` uses that directory. Load errors surface to the caller.

## Explicit mock mode

```python
import pandas as pd
from fraud.predict import MockPredictor, score

row = pd.DataFrame([{"TransactionID": "demo-1", "TransactionAmt": 42.50}])
response = score(row, mock=True)
# For a development service that keeps one reusable object:
same_response = MockPredictor().score(row)
```

Mock rows have `mode="mock"`, `model_id="mock"`, a constant synthetic score of 0.5, null probability, loss and flag, and an empty reasons list. Applications should label these as mock responses. Artifact errors never switch the service to mock mode.

## Final-model handoff

The team selected the November 3 tuned XGBoost refit, seed 42, with `fe_v2`. The booster stores 1,741 rounds and has best iteration 1640. The prediction backend and SHAP explanations use the same half-open range `(0, 1641)`. Leo independently confirmed that this PR's `fe_v2` refactor reproduces the frozen model's archived validation scores exactly. The local synchronization verified the frozen booster metadata and tested iteration-range alignment and preprocessing compatibility with fixtures. Full validation parity was not rerun locally. [Final model freeze in issue #71](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/issues/71)

Deployment still requires exporting the frozen training preprocessing with the booster, checking the exported artifact on the approved validation rows, and supplying the serving calibrator and final decision threshold from #74. The prototype installs no default calibration or threshold.

For a different model or ensemble, implement a `ModelBackend.predict(features)` method that returns one finite score in [0, 1] and up to three JSON-ready reasons per row. Use an empty reason list if attribution for the served score is unavailable. Supply its frozen `Preprocessor.transform(df)` implementation and wire its artifact reader to the backend identifier. Keep response assembly, threshold policies, and the API and dashboard contracts in `Predictor`. A calibrator must match the adapter's score scale and ranking.
