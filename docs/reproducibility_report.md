# Preliminary reproducibility check

November Task #24 ([issue #80](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/issues/80)) · November 30, 2026

A contributor ran this check in a separate temporary clone on Windows x64. It covers software behavior and regeneration from archived validation artifacts. Independent verification and reproduction of trained-model performance remain pending.

## Environment and inputs

- Interpreter: CPython **3.13.15**, AMD64. The README records 3.13.5 as the version previously used. This run covers one Windows/Python combination.
- The temporary clone came from GitHub, outside the development checkout. Its new virtual environment had system site-packages disabled. It did not inherit the workspace's environment or Python import path.
- The installation procedure follows the README. The commands below use the virtual environment's interpreter directly, which is equivalent to activating it first.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pip check
```

| Remote branch | Verified revision |
|---|---|
| `main` | `7e32c62fe7bd7a7c91e586869bc9029fd8d89e01` |
| `orator/nov-task23-streamlit-dashboard` | `60e471fa4dcf7214eb100fbcc8b0b6410b922e48` |
| `orator/nov-task10-history-features` | `55127b504e789ca502497c5700502be4ba458b92` |
| `orator/nov-task11-leakage-review` | `618c70f9026348420a05dbdd8e8b58c4e887837f` |
| `orator/nov-task20-model-comparison` | `05702676e429bedfe08dd81b63fcc5a44a067c8f` |
| `orator/nov-task18-error-analysis` | `05efdf29081a6050da23be6f495ccf872b8e2fdb` |

The dashboard branch includes SHAP (`f1aabb0`), model serving (`5389aae`), and FastAPI (`ae0eb8f`). The independent branches use the same fresh environment after switching the temporary checkout. The three per-row archives used for figure generation are previously downloaded **validation-only** LightGBM score exports documented with Task #20. The experiment archives supply the other figure inputs.

## Installation and dataset setup

Both install commands succeeded and `pip check` reported no broken requirements. The editable `fraud 0.1.0` package imported from the temporary clone. Imports also succeeded for the API, dashboard, XGBoost tuning, MLP, FT-Transformer, categorical processing, and evaluation modules. Key installed versions were pandas 3.1.1, PyArrow 26.0.1, XGBoost 3.4.1, PyTorch 2.15.0, FastAPI 0.165.0, Uvicorn 0.55.0, Streamlit 1.67.0, Matplotlib 3.11.2, and pytest 9.2.0. The current requirements resolve on this environment and do not lock these versions.

The fresh clone contained `data/`, `docs/`, `notebooks/`, `results/`, `scripts/`, `splits/`, `src/`, and `tests/`. The archived validation ID file was present. `python scripts/setup_data.py --help` worked, and running setup without Kaggle credentials returned the documented credential error before download. The Kaggle competition agreement, authenticated download, checksum verification against real downloads, and full dataset materialization remain unverified. The data setup guide points to `fraud.data.load_data("train")`, but the module currently contains only a docstring. Readers following that example cannot import or call the advertised helper.

## Test exclusions

The tests were inspected before execution. Tests that train a predictor or fit a calibrator were deselected by exact pytest node prefix. The real split-manifest test was also deselected to avoid reading the sealed split manifest. The simulated split tests and preprocessing-only tests, such as fitting training category counts or a quantile transform, use synthetic inputs and remain eligible.

| Test file | Deselected nodes and reason |
|---|---|
| `test_analyze_tuned.py` | `test_analysis_runs` trains XGBoost before analysis. |
| `test_explain.py` | `test_shap_sums_to_raw_margin_and_finds_signal` and, where present, `test_shap_uses_early_stopped_prediction_range_and_explicit_override` train XGBoost. |
| `test_history.py` | `test_paired_runner_uses_only_train_valid` fits six XGBoost models. |
| `test_mlp_baseline.py` | Both parameterizations of `test_end_to_end_learns_and_logs` fit MLPs. |
| `test_split.py` | `test_committed_split_files_match_expected_sizes` reads the sealed ID manifest. |
| `test_thresholds.py` | `test_platt_crossfit_is_monotone_within_halves_and_calibrated` fits two logistic calibrators. |
| `test_xgboost_baseline.py` | `test_end_to_end_trains_and_logs` and `test_fe_v2_trains_end_to_end` fit boosters. |
| `test_xgboost_tuning.py` | `test_sweep_resumes_and_refits` tunes and refits XGBoost. |

## Non-training test results

| Checkout and scope | Passed | Failed | Skipped | Deselected |
|---|---:|---:|---:|---:|
| Dashboard and serving stack, full suite | 82 | 0 | 0 | 10 |
| Main, full suite | 25 | 0 | 0 | 9 |
| Task #10, `test_history.py` | 6 | 0 | 0 | 1 |
| Task #11, `test_history.py` | 7 | 0 | 0 | 1 |
| Task #20, `test_model_comparison.py` | 5 | 0 | 0 | 0 |
| Task #18, `test_error_analysis.py` | 10 | 0 | 0 | 0 |
| Combined trial integration, full suite | 104 | 0 | 0 | 11 |

The rows overlap and should be read separately. The dashboard suite exercised SHAP reason mapping and family aggregation on synthetic contributions, prediction serialization with test doubles, the FastAPI mock contract, and dashboard rendering. Real-booster SHAP additivity and early-stopping parity remain outside this run because the existing tests fit boosters. Pandas emitted warnings for `DataFrame.drop(inplace=True)` in the XGBoost preprocessing path. The shorthand `pytest -q` in the README needs a separate no-training recipe with explicit exclusions.

A one-row synthetic fixture also confirmed a canonical-data loading bug. Passing the Parquet path explicitly loaded it successfully. With the same file at the configured default path, the loader attempted to open `data/raw/train_transaction.csv`. Until it is fixed, pass the canonical path explicitly when using the XGBoost CLI with the team's Parquet.

## Archived result regeneration

| Archive | Regenerated PNGs | Verification |
|---|---:|---|
| Task #20 model comparison | 13 | All PNGs matched byte-for-byte. The 45-row metrics CSV matched numerically, with 21 floating-point text differences and maximum absolute difference of `1.11 × 10⁻¹⁶`. |
| Task #18 October tuned XGBoost | 2 | Both PNGs matched byte-for-byte. The caught/missed profile had one floating-point text difference of `5.55 × 10⁻¹⁷`. Both summary CSVs matched. |
| Task #18 native LightGBM baseline | 2 | Both PNGs and all five accompanying CSV/JSON files matched. |

From the applicable pinned revisions, run the commands below with the fresh environment active. Place the three optional LightGBM exports (`lgbm_baseline.csv`, `lgbm_encoded.csv`, and `lgbm_first.csv`) under `data/model_comparison_scores/` to regenerate the precision-recall figure and the LightGBM error analysis. The comparison script found Task #10's JSON in its pinned Git revision in the full clone. For shallow checkouts, provide that JSON explicitly with `--history PATH`. The LightGBM error command uses the archived baseline's inclusive 0.5 cutoff. October XGBoost's historical top-5% review analysis uses a different operating point. [Model comparison input sources](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/blob/05702676e429bedfe08dd81b63fcc5a44a067c8f/docs/model_comparison.md) · [Error analysis input sources](https://github.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/blob/05efdf29081a6050da23be6f495ccf872b8e2fdb/docs/error_analysis.md)

```powershell
python scripts/generate_model_comparison.py --out reports/task24/comparison
python scripts/analyze_prediction_errors.py --october-archive results/oct_analysis --out reports/task24/october_xgboost
python scripts/analyze_prediction_errors.py --transactions data/model_comparison_scores/lgbm_baseline.csv --predictions data/model_comparison_scores/lgbm_baseline.csv --threshold 0.5 --validation-ids splits/valid_ids.csv --period "Native LightGBM baseline - validation days 122-151" --top-n 0 --out reports/task24/lightgbm_baseline
```

## Live FastAPI and Streamlit smoke test

Both documented default ports were occupied. The fresh-clone retry used the same entry points with alternate loopback ports. The separate processes successfully bound to their ports and returned HTTP 200 for the FastAPI and Streamlit readiness checks. The API marked scoring ready and the real model unavailable in explicit mock mode. It returned a labeled synthetic sample set and serialized predictions for both samples, with null flag decisions. Streamlit's AppTest selected and scored a sample through that live FastAPI process. The UI displayed a simulated score of `0.5000` and the review decision as unavailable. The live API log confirmed the dashboard's request. The UI check used AppTest alongside the running Streamlit server.

```powershell
# API terminal
$env:FRAUD_MOCK_MODE = "true"
python -m uvicorn fraud.api:app --host 127.0.0.1 --port 18024

# Dashboard terminal
$env:FRAUD_API_URL = "http://127.0.0.1:18024"
python -m streamlit run src/fraud/dashboard.py --server.address 127.0.0.1 --server.port 18524
```

## Trial integration

Local trial merges applied Task #10, Task #11, the Task #23 stack (including Tasks #17, #15, and #21), Task #20, and Task #18 to the pinned main revision in that order. All merged cleanly. The combined suite passed, with the same explicit exclusions. No task branch or remote ref was modified.

A synthetic integration probe found a separate compatibility gap. After the merge, the serving preprocessor accepted `fe_v2_history` because it inherits the training feature-set list. It returned an amount-only feature schema for a fixture containing amount and timestamp, without constructing history. An export using this configuration can encode the wrong feature schema for a history-trained model. The serving preprocessor should explicitly allow its supported feature sets (`raw_all_v1` and `fe_v2`) until a history-aware backend is available.

## Suggested follow-ups

1. Fix default canonical Parquet loading and add a synthetic regression test. Document `--data data/train_merged_v1.parquet` as the current XGBoost baseline workaround.
2. Replace the stub loader example in the data guide with a working Parquet example or implement the documented helper.
3. Add a documented non-training test command or pytest markers so reviewers can exclude all fitting and sealed-manifest checks in future checkouts.
4. Reject history feature sets explicitly in serving until inference supports them. Test the accepted sets against the integrated training list.
5. Remove deprecated pandas `inplace` usage and publish a tested dependency lock or constraints file for repeatable installs and stable archive rendering.

## Remaining reproducibility checks

- **Software:** Verified installation and non-training behavior on one Windows/Python environment. Real scoring still needs the selected fitted artifact, frozen preprocessing, calibration and operating policy, and training-to-serving prediction and SHAP parity checks. A second reviewer should repeat the check.
- **Archived results:** Verified regeneration of 17 existing validation figures from saved metrics and authorized validation exports. Full regeneration depends on continued access to the three score exports and the Task #10 JSON.
- **Actual model performance:** Training-based reproduction of headline metrics remains pending. It requires the authorized dataset and frozen split, the selected model and settings, reference outputs and tolerances, and an independent run. The sealed blind partition stayed untouched. No models or calibrators were fitted, and the full dataset was never downloaded.
