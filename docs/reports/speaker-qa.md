# Banking 1A Speaker Q&A and Demo Backup

For a stalled demo, go to **slide 14**, explain the saved model score and queue export, then return to **slide 11** for the client decision. Close on **slide 12**.

[Speaker guide](presentation-script.md) · [Live and narrated demo](https://banking-1a-review.streamlit.app/) · [Final project report](final-project-report.md)

## Why average precision?

Average precision summarizes precision across recall levels as we move down the ranked list. The blind fraud rate is 3.50%, so a random ranking has average precision near 0.035. Report case recall and alert precision at the review budget as well, because AP alone does not fix the workload.

## Did tuned XGBoost beat every alternative?

On the full validation benchmark shown, tuned XGBoost led the listed baselines in AP and 5% case recall. The full-window XGBoost mean was 0.682 over three seeds. On the later validation half the three-tree stack beat its matching XGBoost rerun (0.6282 vs 0.6075 AP). Keep those experiments separate. The stack was judged only on validation, and the final report gives blind metrics for frozen XGBoost.

## What would have made you choose the stack?

The predeclared rule required credible savings improvement at the primary 1% expected-loss budget. With 414 reviews on a 15-day judge window, the stack’s estimated gain averaged $6,073, but each paired 95% interval crossed zero. The analysis used 1,000 paired row resamples per seed with calibration held fixed. The small sample and potential day-level dependence limit what that bootstrap can establish.

## Is the return on investment proven?

The $183,543 and $83,970 figures are modeled savings. They assume $5 per review, a $20 chargeback fee and full prevention of reviewed fraud losses. The observed outcomes are labeled dollars and cases present in the queue. A prospective pilot needs measured reviewer time, chargeback costs, intervention effectiveness and customer friction.

## How did you handle leakage and missing data?

Train, validation and blind windows follow transaction time. Encoders and frequency statistics were fitted on training only. The final model and validation-derived policy were frozen before final scoring. A separate untuned baseline had earlier access to the blind month, so describe the frozen model’s single scoring run precisely. Identity coverage was 24.4%. We kept missing values and a separate has_identity flag.

## Do we outperform Banking 1B?

Their final deck reports a different holdout window and model setup. A direct performance claim would require identical transaction IDs, split dates, feature access, scoring rules and review budgets. Our supported comparisons use matched internal evaluation and show direct decision economics at the same workload.

## What is live and what can TreeSHAP explain?

The public app shows archived aggregate results and synthetic queue examples. The local demo uses the real frozen XGBoost model on synthetic inputs. TreeSHAP describes contributions to the model’s raw score. It does not prove fraud or identify a causal variable. The export records model and policy identifiers and queues only a consistent scored batch.

## What might change the recommendation?

A client prioritizing case volume or fewer false alerts might favor probability ranking. A fixed threshold can change staffing as scores drift. A pilot can compare both rankers on fresh labeled payments, monitor missing-identity coverage and measure prevention and analyst costs before deciding.
