# Banking 1A: Online Payment Fraud Detection

## Final project links

- **Team presentation** · [Google Slides](https://docs.google.com/presentation/d/1EvQKjLAaFOMc2Uphr5F91gjYZDFGpqwf8M9NT67DmCY/edit) · [Download PowerPoint](https://raw.githubusercontent.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/ad29da36350338fc85366e82356ff3d7c596a6ae/docs/reports/banking-1a-final.pptx) · [Speaker Q&A and offline backup](docs/reports/speaker-qa.md)
- **Demo** · [Open Streamlit](https://banking-1a-review.streamlit.app/) and select **Demo video** · [Download the 63-second MP4](https://raw.githubusercontent.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/f252238630934ee34833a31fb0e1658efeddff5d/docs/demo/banking-1a-demo.mp4) · [Transcript](docs/demo/transcript.md)
- **Project** · [Final report](docs/reports/final-project-report.md) · [Blind-test evidence](docs/blind_test_results.md) · [Local setup](docs/dashboard.md) · [Streamlit deployment](docs/streamlit_deploy.md)

Slides 13–15 cover the evaluation audit, offline demo, and technical questions.

With **868 reviews per ranking** on the blind test, expected loss captured **39.2%** of fraud dollars and fraud probability captured **16.0%**. A frozen expected-loss cutoff captured **44.1%** with **953 reviews**.

---

**Banking 1A** · Break Through Tech AI Studio, Fall 2026 · Payments industry challenge

We're building a fraud-risk model for card-not-present (online) payments on the IEEE-CIS dataset. It ranks transactions so a fraud team with a fixed daily review budget catches as much fraud, and as many fraud dollars, as possible, and it explains why each transaction was flagged.

📄 **Model card:** [`docs/model_card.md`](docs/model_card.md) · **Blind test results:** [`docs/blind_test_results.md`](docs/blind_test_results.md) · Progress report (PDF): [`docs/reports/progress_report_oct2026.pdf`](docs/reports/progress_report_oct2026.pdf) · Milestone 1 EDA report: [`docs/reports/milestone1_eda_and_baselines.pdf`](docs/reports/milestone1_eda_and_baselines.pdf)

---

## 👥 Team Members

| Name | GitHub Handle | Contribution |
|---|---|---|
| Mohit Unecha | [@MohitUnecha](https://github.com/MohitUnecha) | Business objective and evaluation framework, literature review, GitHub board and issues, XGBoost baseline and tuning, deep learning literature review, MLP baseline, SHAP attribution, threshold calibration, milestone write-ups |
| Leonel Andrade | [@leoAndrade2332](https://github.com/leoAndrade2332) | Repo skeleton, Kaggle download script, canonical merged dataset, chronological split and split check, October board, CatBoost baseline and tuning, logistic regression and random forest baselines, ensemble and its 3-seed check, final-model comparison, frozen operating policy, blind test, operating points, robustness by segment, model card |
| Orator Murambiwa | [@OratorMurambiwa](https://github.com/OratorMurambiwa) | Categorical encoding, customer-ID feasibility, LightGBM baseline and tuning, FT-Transformer, customer-history features, leakage review, SHAP reason codes, prediction pipeline, scoring API, Streamlit dashboard, model comparison figures, error analysis, reproducibility audit |
| Refilwe Pitso | [@WCMREFILWE](https://github.com/WCMREFILWE) | Shared evaluation module, dollar-capture metrics, drift re-check |

Early project collaborators included Faizah Khan ([@faizahkh](https://github.com/faizahkh)), Nicholas Sims ([@cellphoneuser-n](https://github.com/cellphoneuser-n)) and Emily Silkina. The [October milestone review](docs/october_milestone_review.md) records task ownership and handoffs.

**AI Studio Coach:** Harshini Donepudi ([@HarshiniDonepudi](https://github.com/HarshiniDonepudi)) · **Challenge Advisor:** Debasmita Das ([@StarkArya30](https://github.com/StarkArya30))

---

## 🎯 Project Highlights

- Built a reproducible pipeline for 590,540 labeled online payments, with a frozen chronological split spanning 420,066 training, 85,044 validation and 85,430 blind-test transactions.
- Selected tuned XGBoost after its three-seed validation AUPRC reached 0.682. On the blind month, the frozen model reached 0.588 AUPRC.
- At the same 868 reviews, expected-loss ranking captured 39.2% of labeled fraud dollars versus 16.0% for fraud-probability ranking. The probability queue caught more fraud cases.
- Built a scoring API and analyst workbench with calibrated fraud probabilities, expected-loss rankings, TreeSHAP reason codes and ranked CSV export.

---

## 👩🏽‍💻 Setup and Installation

### Setup
1. Clone the repo and open the folder in VS Code.
2. Create and activate a venv: `python -m venv .venv`, then `.venv\Scripts\Activate.ps1` (Mac/Linux: `source .venv/bin/activate`).
3. `pip install -r requirements.txt` then `pip install -e .`
   (For a smaller PyTorch install on CPU: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.)
4. Set `KAGGLE_API_TOKEN` (see `.env.example`). Python version used: 3.13.5
5. Run the tests: `pytest -q` (synthetic data, no download needed).

### Run the fraud review demo

From the repository root in a Python 3.12 virtual environment:

```sh
python -m pip install -r requirements-demo.txt
python -m streamlit run src/fraud/dashboard.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. **Review policy** compares 1% and 5% review targets on the archived blind month. **Sample queue** shows why sorting by expected loss can put a different payment first. Both work without Kaggle files or a running API.

For real scores and TreeSHAP reasons on illustrative or approved local inputs, follow the [frozen-model setup](docs/dashboard.md#enable-frozen-model-scoring). The [scoring API guide](docs/scoring_api.md) also documents explicit mock mode.

### Repo layout
- `scripts/`: runnable programs (data download, dataset build, split, analysis)
- `src/fraud/`: shared importable code (`split`, `explain`, `thresholds`, `models/`)
- `splits/`: frozen split ID files (never regenerate)
- `results/`: experiment registry (`registry.jsonl`) and run summaries
- `notebooks/<name>/`: personal exploration
- `tests/`: automated checks
- `docs/`: write-ups, figures and PDF reports

### Team etiquette
- No data in the repo. The Parquet file lives in the shared Drive folder.
- Work on a branch, open a PR, and get one teammate review before merging.
- Shared code lives in `src/`, not notebooks.

### Getting the data
1. Accept the competition rules: https://www.kaggle.com/competitions/ieee-fraud-detection/rules
2. Generate a token at https://www.kaggle.com/settings/api and set it as `KAGGLE_API_TOKEN`
   (Windows: `setx KAGGLE_API_TOKEN "your_token"`, then fully restart VS Code).
3. Run `python scripts/setup_data.py`

Files land in `data/raw/` (ignored by Git). The script stops with an ERROR if anything is missing or doesn't match `scripts/data_manifest.json`.

**Colab:** add the token in the Secrets panel (key icon) as `KAGGLE_API_TOKEN`, then run:
```python
import os
from google.colab import userdata
os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")
```

### Getting the merged dataset
Download `train_merged_v1.parquet` from the team Google Drive folder into this repo's `data/` folder, then load it as described in `docs/DATA.md`. To rebuild it from the raw Kaggle files instead, run `python scripts/setup_data.py`, then `python scripts/build_dataset.py` (a few minutes).

### Reproducing the main results
```bash
python -m fraud.models.xgboost_baseline --feature-set fe_v2 --learning-rate 0.1      # Sept #19 baseline
python -m fraud.models.xgboost_tuning --trials 60 --report-dir reports/xgboost_tuned # Oct #8 (about 3 h on 2 CPUs)
python scripts/analyze_tuned_xgboost.py --model-dir reports/xgboost_tuned --out reports/oct_analysis  # Oct #18, #19
python -m fraud.models.mlp_baseline --loss focal                                     # Oct #14
python scripts/compare_final_candidates.py                                           # Nov #13 final-model comparison
python scripts/freeze_operating_policy.py                                            # Nov #16 policy frozen on validation
python scripts/report_operating_points.py                                            # Nov #16 operating points (from saved blind-test scores)
python scripts/robustness_by_segment_task19.py                                       # Nov #19 robustness (from saved blind-test scores)
```

The blind test is scored once by `scripts/score_blind_test.py` (Nov #14), which refuses to run again once its results exist. The other blind-test reports read its saved scores. Results files are never overwritten, so rerun into a fresh clone.

---

## 🏗️ Project Overview

This project is part of the **Break Through Tech AI Program's AI Studio**, where teams of fellows work on a real business problem with a host company. Banking 1A worked on a payments industry challenge advised by Debasmita Das.

**Objective:** stop fraudulent online payments before they settle, without blocking so many legitimate customers that it hurts revenue and trust. Concretely, rank transactions so a fraud operations team with a fixed review capacity (1% or 5% of daily volume) catches the most fraud and fraud dollars, while keeping the false-positive rate under 1% ([`docs/business_objective.md`](docs/business_objective.md)).

**Scope by milestone:** September covers data understanding, preparation and baselines. October covers tuning, deep neural networks and explainability. November covers evaluation on the blind test, robustness, explainability and a prototype that returns a fraud score with reasons.

**Why it matters:** card-not-present fraud is the largest share of card fraud losses. Every missed fraud costs the transaction amount plus chargeback fees, and every false alarm costs analyst time and customer goodwill. A model that ranks by money at risk lets a small team protect more dollars with the same effort.

---

## 📊 Data Exploration

**Dataset:** [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) (Vesta, via Kaggle). 590,540 labeled transactions over about 6 months, with 20,663 frauds (3.5%), across 394 transaction and 41 identity columns. Most columns are anonymized (V1–V339, C1–C14, D1–D15, M1–M9, id_01–id_38). The merged Parquet file is 84 MB and about 1 GB in memory.

**Preparation:** we left-joined identity onto transactions (only 24% have an identity record) with a `has_identity` flag, stored the data in memory-efficient types, and split it chronologically by day (train days 0–121, validation 122–151, blind test 152–182).

**Key EDA findings** (full write-ups: [`docs/literature_review.md`](docs/literature_review.md), [Milestone 1 PDF](docs/reports/milestone1_eda_and_baselines.pdf)):
- **The fraud rate drifts**: 2.5% in the first month, 3.4% to 4.4% after. Twenty features shift strongly over time, led by browser version (id_31).
- **Missingness is informative**: a missing billing address goes with an 11.3% fraud rate vs 2.5%, and the V columns fall into 14 shared-missingness blocks.
- **High-cardinality categories**: card1 has 12,295 values and DeviceInfo 1,556, so we use frequency encoding or native categorical handling.
- **Customer ID can be rebuilt** (card1 + addr1 + day − D1, which matches D3 95% of the time). Fraud labels spread across a customer's transactions, a leakage risk we control with time-based splits and past-only features.

![Weekly fraud rate across the split](docs/figures/september/fraud_weekly.png)

*Figure 1. Weekly fraud prevalence shifts over time. The chronological split preserves this drift so the blind month reflects the change a deployed model would face.*

![Fraud rate when a field is missing vs present](docs/figures/september/missing_fraud.png)

*Figure 2. Fraud was labeled in 11.3% of payments with a missing billing address versus 2.5% when the field was present. This association made missingness useful to retain during modeling.*

---

## 🧠 Model Development

| Model | Notes |
|---|---|
| XGBoost (`fe_v2`) | Raw features plus train-only frequency encodings, normalized D columns, hour and amount features. Native categorical splits |
| XGBoost tuned | Optuna TPE, 60 trials on a 150k-row sample, median pruning, refit on all training rows over 3 seeds ([write-up](docs/xgboost_tuning_results.md)) |
| LightGBM | Native categorical baseline and Optuna tuning (Orator) |
| CatBoost | Baseline, then Optuna tuning refit over 3 seeds ([write-up](docs/catboost_tuning_results.md)) |
| Logistic regression, random forest | Classical baselines on frequency-encoded features |
| MLP | Categorical embeddings, quantile-normalized numerics, missing-pattern flags, focal loss vs weighted BCE ([write-up](docs/mlp_baseline_results.md)) |
| FT-Transformer | Second deep learning model on reduced features ([write-up](docs/ft_transformer_results.md)) |
| Ensemble | Rank and log-odds averaging and stacking of XGBoost, LightGBM and CatBoost, checked over 3 seeds ([write-up](docs/ensemble_results.md)) |
| Customer history | Past-only velocity features; they lowered AUPRC by 0.004 and are not used ([write-up](docs/xgboost_history_results.md)) |

**Training setup:** frozen chronological split (`splits/`, id `chrono-v1-c3eab22dc2`); early stopping, model choice, calibration and thresholds on validation; the final model was frozen before its single blind scoring run. An earlier untuned baseline accessed that period separately ([evaluation audit](docs/blind_test_results.md)).

**Metrics:** AUPRC first, then fraud caught at 1% and 5% review rates, fraud-dollar capture, precision, recall, false-positive rate and KS. ROC-AUC is reported second because it looks strong on imbalanced data. Every run is logged to `results/registry.jsonl`.

---

### Code highlights

| File | Purpose |
|---|---|
| [`src/fraud/split.py`](src/fraud/split.py) | Loads chronological split assignments and keeps model runs aligned. |
| [`src/fraud/models/xgboost_tuning.py`](src/fraud/models/xgboost_tuning.py) | Tunes the boosted-tree model with Optuna and records validation performance. |
| [`scripts/freeze_operating_policy.py`](scripts/freeze_operating_policy.py) | Fits calibration and freezes the review policy on validation. |
| [`src/fraud/predict.py`](src/fraud/predict.py), [`src/fraud/explain.py`](src/fraud/explain.py) | Produce scores and TreeSHAP reason codes for individual payments. |
| [`src/fraud/dashboard.py`](src/fraud/dashboard.py), [`src/fraud/api.py`](src/fraud/api.py) | Expose the model through the analyst workbench and scoring API. |

## 📈 Results & Key Findings

Expected loss is calibrated fraud probability multiplied by the sum of the payment amount and the assumed chargeback fee. Both rankings below use the same frozen model and daily review quota.

| Ranking on the blind month | Reviews | Fraud dollars captured | Fraud cases caught | Alert precision |
|---|---:|---:|---:|---:|
| Expected loss | 868 | 39.2% | 14.7% | 50.6% |
| Fraud probability | 868 | 16.0% | 25.0% | 86.3% |

The frozen $107.74 expected-loss cutoff captured 44.1% of fraud dollars while using 953 reviews. See the [final report](docs/reports/final-project-report.md) for cost assumptions and the 5% review-budget results.

| Model (validation split) | AUPRC | ROC-AUC | Fraud caught, top 1% | Fraud caught, top 5% |
|---|---|---|---|---|
| **XGBoost tuned (3 seeds)** | **0.682 ± 0.001** | **0.935** | 28.2% | **71.2%** |
| LightGBM tuned | 0.668 | | 28.1% | 69.8% |
| XGBoost `fe_v2` | 0.664 | 0.913 | 28.2% | 69.8% |
| CatBoost tuned (3 seeds) | 0.659 ± 0.002 | 0.939 | 27.9% | 68.4% |
| XGBoost raw features | 0.620 | 0.917 | 27.8% | 65.8% |
| MLP, focal loss (3 seeds) | 0.536 ± 0.008 | 0.906 | 25.2% | 60.1% |
| FT-Transformer | 0.471 | | 24.0% | 54.0% |
| Random forest | 0.453 | 0.895 | 23.1% | 52.9% |
| Logistic regression | 0.383 | 0.843 | 20.7% | 47.2% |

At a 1% review rate the ceiling is 29.5% (851 reviews, 2,884 frauds), so the 5% column separates the models better. The ensemble was compared on the later half of validation only, because its stacker was fitted on the first half: log-odds stack 0.6282 vs 0.6075 for tuned XGBoost (mean of 3 seeds). The full set of figures is in [`docs/model_comparison.md`](docs/model_comparison.md).

**Final model on the blind test** (frozen tuned XGBoost, scored once on days 152 to 181; [`docs/blind_test_results.md`](docs/blind_test_results.md)):

| | Blind test | Validation |
|---|---|---|
| AUPRC | **0.588** | 0.680 |
| ROC-AUC | 0.911 | 0.936 |
| Fraud caught, top 1% / top 5% | 26.0% / 63.0% | 28.3% / 70.8% |
| 1% rule by expected loss (≥ $107.74): fraud dollars caught | **44.1%** | 45.9% |
| 1% rule: transactions reviewed | 1.12% (32 a day) | 1.00% (28 a day) |
| 1% rule: net savings over 30 days (placeholder costs) | **$207,240** | $217,447 |

Ranking quality drops one month out, as the within-month drift on validation predicted, but the dollar result holds. Operating points: [`docs/operating_points.md`](docs/operating_points.md).

**Operating point** ([`docs/threshold_calibration.md`](docs/threshold_calibration.md)):

![Fraud dollars caught by review budget](docs/figures/october/dollar_capture_by_strategy.png)

**Explainability** ([`docs/shap_attribution.md`](docs/shap_attribution.md)):

![Why transactions get flagged](docs/figures/october/flag_reasons.png)

**Fairness note:** the dataset has no demographic fields, so we checked performance by segment instead ([`docs/robustness_by_segment.md`](docs/robustness_by_segment.md)). On the blind test, recall at the 5% budget is 78% to 87% for transactions with identity data, desktop or mobile devices, and product codes C and R, but about 44% for product W transactions without identity or device data (65.1% overall).

---

## Discussion and Reflection

The fixed-budget comparison showed why the queue objective matters. Expected-loss ranking directed more review capacity to high-value fraud, while probability ranking found more cases and produced fewer legitimate alerts. The earlier-activity features lowered validation AUPRC by 0.0041 across three seeds, and the ensemble's estimated savings advantage was uncertain. Tuned XGBoost was the simpler choice under the team's decision rule.

Blind-month AUPRC fell from 0.680 to 0.588 for the frozen model. Coverage also varied by segment, particularly when identity and device signals were absent. Both findings support monitoring the model over time and checking coverage on a fresh labeled period before any pilot.

## 🚀 Next Steps

- **Limitations** (full list in the [model card](docs/model_card.md)):
  - Performance drifts over time: AUPRC 0.680 on validation, 0.588 on the blind test month.
  - Recall is much lower for product W transactions without identity or device data.
  - Validation was used for tuning and thresholds, so its scores are slightly optimistic.
  - Real chargebacks arrive weeks late.
  - 24% of model influence comes from anonymized V features.
  - Costs ($20 chargeback, $5 review) are placeholders awaiting advisor sign-off.
- **Done in November:** final model frozen and scored once on the blind test, robustness by week and segment, customer-history features tested (not kept), SHAP reason codes, and a scoring API with a dashboard.
- **Deployment:** review a fixed number of transactions each day rather than using a fixed threshold, and recalibrate monthly ([`docs/operating_points.md`](docs/operating_points.md)).
- **With more time or compute:** a better model for the weak segment, blind-testing the runner-up ensemble, periodic numerical embeddings for deep models on a GPU, and sequence models over each customer's earlier transactions.

---

## 📝 License

The repository currently has no open-source license file. The IEEE-CIS data is subject to the [Kaggle competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules) and isn't redistributed in this repo.

---

## 📄 References

- Vesta / Kaggle. *IEEE-CIS Fraud Detection* dataset and data description. https://www.kaggle.com/c/ieee-fraud-detection · https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203
- Deotte, C. and Yakovlev, K. *1st Place Solution, Part 2.* Kaggle. https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/fraudsquad-1st-place-solution-part-2
- NVIDIA Technical Blog. *Leveraging Machine Learning to Detect Fraud: Tips to Developing a Winning Kaggle Solution.* https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/
- Arun M. *IEEE-CIS Fraud Detection: Top 5% Solution.* Towards Data Science. https://towardsdatascience.com/ieee-cis-fraud-detection-top-5-solution-5488fc66e95f/
- *IEEE-CIS local benchmark with magic-UID ablation.* https://github.com/Edgar100800/ieee-cis-fraud-detection-local-benchmark
- Mishra, P. *A realistic approach to Kaggle's IEEE-CIS Fraud Detection Challenge.* https://medium.com/@mr.priyankmishra/a-realistic-approach-to-ieee-cis-fraud-detection-25faea54137
- Shwartz-Ziv, R. and Armon, A. *Tabular Data: Deep Learning is Not All You Need.* 2022. https://arxiv.org/abs/2106.03253
- Grinsztajn, L., Oyallon, E. and Varoquaux, G. *Why do tree-based models still outperform deep learning on tabular data?* NeurIPS 2022. https://arxiv.org/abs/2207.08815
- Gorishniy, Y. et al. *Revisiting Deep Learning Models for Tabular Data.* NeurIPS 2021. https://arxiv.org/abs/2106.11959
- Gorishniy, Y., Rubachev, I. and Babenko, A. *On Embeddings for Numerical Features in Tabular Deep Learning.* NeurIPS 2022. https://arxiv.org/abs/2203.05556
- Arik, S. O. and Pfister, T. *TabNet: Attentive Interpretable Tabular Learning.* AAAI 2021. https://ojs.aaai.org/index.php/AAAI/article/view/16826
- Somepalli, G. et al. *SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training.* 2021. https://arxiv.org/abs/2106.01342
- *Interpretable versus Learned Encoders for High-Cardinality Fraud Detection.* 2026. https://arxiv.org/html/2607.00477
- Lin, T.-Y. et al. *Focal Loss for Dense Object Detection.* ICCV 2017. https://arxiv.org/abs/1708.02002
- Chen, T. and Guestrin, C. *XGBoost: A Scalable Tree Boosting System.* KDD 2016. https://arxiv.org/abs/1603.02754
- Akiba, T. et al. *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD 2019. https://arxiv.org/abs/1907.10902
- Lundberg, S. M. et al. *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence, 2020. https://arxiv.org/abs/1905.04610

---

## 🙏 Acknowledgements

Thank you to our Challenge Advisor **Debasmita Das**, our AI Studio Coach **Harshini Donepudi**, and the Break Through Tech AI team, including **Dr. Uohna June Thiessen** and **Hari Raghavan**, for their guidance and support.
