# Payment fraud review demo

From the repository root in a Python 3.12 virtual environment:

```sh
python -m pip install -r requirements-demo.txt
python -m streamlit run src/fraud/dashboard.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. On macOS, XGBoost needs the OpenMP runtime. With Homebrew, install it with `brew install libomp` if it is missing.

## Two-minute walkthrough

1. Open **Review policy** at **1%** and **Fixed daily count**. Both rankings use **868 reviews** over 30 days. Expected-loss ranking captures **39.2%** of fraud dollars and probability ranking captures **16.0%**. Probability ranking catches more fraud cases and has higher precision at that workload.
2. Select **Frozen cutoff**. The expected-loss cutoff captures **44.1%** of fraud dollars and uses **953 reviews** (**1.12%** realized). Open weekly workload to see why a fixed cutoff can exceed planned capacity.
3. Open **Sample queue** and keep one review slot. Switch from **Expected loss** to **Fraud probability**. Notice the $620 payment with a lower fraud probability move out of the first position. The table shows which payments each ranking selects at the same capacity. All six sample probabilities are assigned for the walkthrough.
4. If the model API is running, open **Transaction scoring**, select the second synthetic sample, and click **Score transaction** to show model risk, expected loss, the cutoff decision, and available TreeSHAP reasons. **Batch scoring** accepts one review window of transactions and can build a capacity-limited queue from complete real-model results.

**Model performance** shows archived validation comparisons and the transaction-history and ensemble experiments. The blind-test policy comparison uses the 1A team’s committed aggregate results. Net savings assume a $5 review cost, a $20 chargeback fee, and that reviewing a fraudulent payment prevents the loss. These were placeholder assumptions.

The demo flow takes inspiration from Banking 1B’s scorer, queue, and performance tabs. The implementation uses 1A’s scoring pipeline, policy, and evidence.

## Enable frozen model scoring

Download `xgboost_tuned.json` and `Data/train_merged_v1.parquet` from the [team Drive folder](https://drive.google.com/drive/folders/1lRprJz8FzoowOI0D1GOYr7P3G_ON9MBC). Use the same environment as Streamlit.

```sh
python scripts/export_final_model.py \
  --model /path/to/xgboost_tuned.json \
  --dataset /path/to/train_merged_v1.parquet

FRAUD_MOCK_MODE=false FRAUD_MODEL_DIR=models/serving/frozen-xgboost \
  python -m uvicorn fraud.api:app --host 127.0.0.1 --port 8000
```

The exporter checks the booster SHA-256 and split ID, rebuilds preprocessing from the original training rows, and reproduces the committed calibration deciles and four operating points on all 85,044 validation rows. With the original `valid_scores.npy`, pass `--validation-scores /path/to/valid_scores.npy` to additionally verify every raw score exactly. The exporter uses the existing model, calibrator, and cutoff. It reads train and validation rows and saves the serving bundle under the ignored `models/` directory. Keep the model bundle, row-level inputs, and scoring exports local. The policy displays as provisional because the cost assumptions await approval.

In real mode, `GET /samples` returns synthetic examples with all required columns for the loaded bundle. The scorer runs the actual model on these invented inputs. Custom JSON and CSV inputs must include every raw column specified in the model manifest. A blank CSV field becomes a JSON null. Use one review window for a batch queue. Its capacity is independent of the fixed operating cutoff, so the table shows both queue membership and the model's cutoff flag. Download the selected rows in rank order with **Download review queue CSV**. The download includes the queue ranking, model ID and cutoff. The queue requires every batch to succeed under one model and cutoff. The full results CSV remains available after partial or mixed scoring, with failed rows and policy values visible. CSV exports prefix formula-like text with an apostrophe for spreadsheet use.

## Settings

| Setting | Default or behavior |
|---|---|
| `FRAUD_API_URL` | `http://127.0.0.1:8000`. Set it in the Streamlit process to point to a scoring API. |
| `FRAUD_COMPARISON_DIR` | Optional path to the Task #20 experiment figures and metrics. |
| `FRAUD_HISTORY_RESULTS` | Defaults to `results/xgboost_history_nov_task10.json`. |

To test the transport with mock scores, set `FRAUD_MOCK_MODE=true` in the FastAPI process. Streamlit identifies simulated output. See the [API guide](scoring_api.md) and [artifact contract](prediction_pipeline.md).

## Working screenshots

[Review policy](demo/screenshots/review-policy.png) shows the hosted archive comparison. [Frozen-model scoring](demo/screenshots/frozen-model-score.png) and the [ranked CSV queue](demo/screenshots/review-queue-export.png) show the local model on synthetic inputs.
