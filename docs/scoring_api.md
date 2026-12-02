# Scoring API prototype

November Task #21 ([issue #77](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/issues/77))

## Startup

From the repository root, install the project and its requirements.

```sh
python -m pip install -r requirements.txt
python -m pip install -e .
```

For local development without artifacts, explicitly enable mock mode.

```powershell
$env:FRAUD_MOCK_MODE = "true"
python -m uvicorn fraud.api:app --host 127.0.0.1 --port 8000
```

In Bash, run `FRAUD_MOCK_MODE=true python -m uvicorn fraud.api:app --host 127.0.0.1 --port 8000`. Open `http://127.0.0.1:8000/docs` for the interactive endpoint schemas.

| Environment variable | Behavior |
|---|---|
| `FRAUD_MODEL_DIR` | Directory containing the [Task #15 serving bundle](prediction_pipeline.md). |
| `FRAUD_MOCK_MODE` | Defaults to `false`. Set `true` or `1` to use the mock predictor and skip artifact loading. Use `false` or `0` for model mode. Other values fail startup with a configuration error. |

For real scoring, set `FRAUD_MOCK_MODE=false` (or unset it), set `FRAUD_MODEL_DIR` to the trusted bundle directory, then run the same Uvicorn command. Restart the service after replacing the bundle.

## Architecture

FastAPI validates JSON with Pydantic, converts the rows to a DataFrame, and calls the shared `predictor.score(df)`. Each service worker loads its predictor once during startup through the FastAPI lifespan hook. Missing or incompatible artifacts leave scoring unavailable; mock mode requires an explicit setting. The bundle controls calibration, costs, thresholds, and ranking. Model score, reason codes, calibrated probability, expected loss, and flag decisions come from the shared prediction pipeline. [FastAPI lifespan documentation](https://fastapi.tiangolo.com/advanced/events/)

## Endpoints

| Method and path | Result |
|---|---|
| `GET /health` | Availability, scoring readiness, real-model readiness, model ID, mode, and policy status. Returns HTTP 503 when scoring is unavailable. |
| `POST /score` | Accepts one transaction object or a nonempty array of up to 100 objects. Always returns an array in input order, including for one transaction. |
| `GET /samples` | Returns a `{"synthetic": true, "transactions": [...]}` envelope. These invented rows include the required columns of the active serving bundle when one is loaded. |

Example health response with mock scoring available.

```json
{
  "status": "available",
  "scoring_ready": true,
  "model_ready": false,
  "model_id": "mock",
  "mode": "mock",
  "policy_status": "unconfigured"
}
```

Example single-transaction request. To send a batch, wrap the transaction objects in a JSON array.

```json
{
  "TransactionID": "synthetic-001",
  "TransactionAmt": 24.50,
  "TransactionDT": 86400,
  "ProductCD": "W"
}
```

`TransactionID` is a nonempty string or integer. `TransactionAmt` is a finite nonnegative number or numeric string. Additional model features remain in their submitted scalar form (string, number, boolean, or null). Each row scored by a real model must include every required raw column from its artifact manifest. Use null for missing feature values that the pipeline supports.

Example response from the mock predictor.

```json
[
  {
    "TransactionID": "synthetic-001",
    "fraud_score": 0.5,
    "fraud_probability": null,
    "expected_loss": null,
    "flagged": null,
    "reasons": [],
    "model_id": "mock",
    "mode": "mock",
    "policy_status": "unconfigured",
    "ranking_rule": null,
    "operating_threshold": null
  }
]
```

In model mode, `fraud_score` is the raw model output. A calibrated probability, expected loss, or flag remains null when its required settings are unavailable. At most three [SHAP reasons](shap_reason_codes.md) can appear per transaction. A populated flag reflects the bundle's fixed operating cutoff.

| Error | Meaning |
|---|---|
| HTTP 413 | More than 100 transactions. Split the request into smaller batches. |
| HTTP 422 | Invalid or empty JSON, invalid field values, or a required model feature is absent. |
| HTTP 500 | Prediction failed or returned an invalid response. |
| HTTP 503 | The service started but has no usable predictor. Check the artifact configuration and restart. |

Error responses from `POST /score` have a `detail` message. Validation reports omit submitted feature values, and internal errors omit artifact paths and stack traces.

## Streamlit handoff

The dashboard can call the API from its Python process. Check health first, then send the samples endpoint's transaction array to `POST /score` when developing in mock mode.

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000", timeout=10.0) as client:
    health = client.get("/health")
    health.raise_for_status()
    if health.json()["mode"] == "mock":
        samples = client.get("/samples")
        samples.raise_for_status()
        response = client.post("/score", json=samples.json()["transactions"])
        response.raise_for_status()
        mock_predictions = response.json()
```

Label mock output visibly and render null values as unavailable. For real scoring, send schema-complete input and display each score, flag, and reason with the returned policy status.

## Remaining final-model work

The team selected the November 3 tuned XGBoost refit (seed 42, `fe_v2`). The serving backend uses boosting rounds 0 through 1640 for scores and SHAP. Leo independently verified exact prediction parity with the archived validation scores. [Final model freeze](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/issues/71)

Real API scoring requires the complete serving bundle with the frozen booster and training preprocessing. Local API verification uses synthetic inputs and mock or injected predictors. The [local export](dashboard.md#enable-frozen-model-scoring) includes the frozen calibrator and expected-loss cutoff from #74. The policy is labeled provisional because the cost assumptions await sign-off. Until the required settings are supplied, the corresponding outputs remain null. [Bundle and output contract](prediction_pipeline.md)
