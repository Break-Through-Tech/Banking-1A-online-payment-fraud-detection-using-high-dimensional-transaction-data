# Fraud detection dashboard

November Task #23 ([issue #79](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/issues/79))

## Setup

From the repository root, install the project and dependencies.

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Start FastAPI in one terminal for development with synthetic scores.

```powershell
$env:FRAUD_MOCK_MODE = "true"
python -m uvicorn fraud.api:app --host 127.0.0.1 --port 8000
```

Start Streamlit in another terminal and open `http://127.0.0.1:8501`.

```powershell
python -m streamlit run src/fraud/dashboard.py --server.address 127.0.0.1 --server.port 8501
```

| Dashboard setting | Default or behavior |
|---|---|
| `FRAUD_API_URL` | `http://127.0.0.1:8000`. Set it in the Streamlit process to point to another scoring API. |
| `FRAUD_COMPARISON_DIR` | `docs/figures/november/model_comparison`. Point to an exported Task #20 directory to show its figures and use its metrics CSV for history results. |
| `FRAUD_HISTORY_RESULTS` | `results/xgboost_history_nov_task10.json` when present. Point to a downloaded Task #10 result JSON to show the paired history metrics. |

Mock mode is set only on FastAPI. For real scoring, set `FRAUD_MOCK_MODE=false` and point `FRAUD_MODEL_DIR` to the fitted bundle before restarting FastAPI. See the [API startup guide](scoring_api.md) and [artifact format](prediction_pipeline.md).

## Using the dashboard

- **Overview.** Check service readiness, active model, serving mode, and policy. The archived AUPRC card refers to the historical validation leaderboard.
- **Transaction Analysis.** Select a synthetic sample from the API or enter a custom transaction as JSON. Edit the fields and submit to score. The response shows the model score, calibrated probability, expected loss, flag decision, and available [SHAP reasons](shap_reason_codes.md).
- **Batch Analysis.** Upload a UTF-8 CSV with `TransactionID`, `TransactionAmt`, and any other required raw input fields. Review the preview, then score and download the sortable result table. The dashboard submits at most 100 rows per API request. Failed chunks are represented as error rows in their original positions. Successful chunks remain available.
- **Model Performance.** Explore full chronological validation AUPRC, review-budget recall, and fraud dollar capture. The ensemble judge half, days 137–151, has a separate chart. Each section identifies its period and archive source.

A minimal mock-mode CSV can look like this.

```csv
TransactionID,TransactionAmt,TransactionDT,ProductCD
synthetic-demo-01,24.50,86400,W
synthetic-demo-02,319.00,90000,C
```

Keep identifiers and categorical codes in their original form. The CSV parser preserves text and leading zeros, and sends blank optional cells as JSON nulls. Real mode requires all raw columns listed in the model's manifest. The result table and download retain the mode, model, and operating policy for each scored row. A missing flag appears as unavailable in the single-transaction view and blank in the batch export.

## Architecture and result sources

`dashboard.py` renders the Streamlit tabs. `dashboard_client.py` calls `GET /health`, `GET /samples`, and `POST /score` and validates their responses against the shared API schemas. It handles request timeouts and preserves input order. All scoring happens in FastAPI. `dashboard_data.py` reads the checked-in validation registry and experiment JSON and CSV files. It can also show the Task #20 figures when supplied. Availability of scoring is independent of availability of the archived reports.

Without the Task #20 directory, the dashboard renders charts from the committed validation metrics. The history panel accepts the Task #10 JSON or the Task #20 metrics CSV. If both are absent, the panel shows the missing source and the other panels remain usable. The dashboard requires no Git branch checkout to use the exports. [Task #10 JSON](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/blob/55127b504e789ca502497c5700502be4ba458b92/results/xgboost_history_nov_task10.json) · [Task #20 comparison guide](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/blob/05702676e429bedfe08dd81b63fcc5a44a067c8f/docs/model_comparison.md)

## Mock-mode screenshot

![Streamlit overview connected to the local mock scoring API](figures/november/dashboard/mock_overview.png)

## Verification

Run `python -m pytest tests/test_dashboard.py tests/test_api.py tests/test_predict.py`. The dashboard tests exercise transport errors, CSV and batch behavior, and tab rendering and mock labels through AppTest. [Streamlit AppTest documentation](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest)

## Remaining final-model dependencies

The selected model is the November 3 tuned XGBoost refit (seed 42, `fe_v2`), and Leo independently verified exact prediction parity with the archived validation scores. The dashboard's performance charts show archived validation experiments. The API readiness panel identifies the active scorer separately, and the charts do not measure its live or final-model performance. [Final model freeze](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/issues/71)

The local dashboard check uses the live API in explicit mock mode. Real operations need the complete serving bundle, and calibrated probabilities, expected loss, and review decisions depend on the serving calibrator, approved costs, and cutoff from #74. The dashboard displays unavailable outputs until the API supplies them. [Serving bundle contract](prediction_pipeline.md)
