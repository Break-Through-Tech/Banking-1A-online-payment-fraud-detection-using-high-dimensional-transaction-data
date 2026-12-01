# Ensemble Across 3 Seeds (November Task #12)

Owner: Leo · Issue #70 · Split `chrono-v1-c3eab22dc2` · Validation split only (blind test untouched)

**Result:** the log-odds stack of tuned XGBoost, LightGBM and CatBoost beats tuned XGBoost alone by **+0.021 AUPRC on average** (0.628 against 0.608), and by at least +0.019 on every seed. That clears the team's 0.01 bar under both readings of the rule. This document reports the evidence only. The final model is a team decision (#71).

## How the check worked

| Step | Setting |
|---|---|
| Inputs | Tuned XGBoost (Oct #8), tuned LightGBM (Oct #10), tuned CatBoost (Nov #8, PR #94), each refit with seeds 42, 43 and 44 |
| Pairing | Seed N of the ensemble uses seed N of every model |
| Stack | Logistic regression on each model's log-odds, fitted on validation days 122 to 136 (43,696 rows) |
| Judging | Every candidate, including each model alone, scored on validation days 137 to 151 (41,348 rows), which the stack never saw |
| Code | `python -m fraud.models.stack_ensemble --scores xgb=... lgbm=... cat=... --out reports/ensemble/seed<N>.json`, then `python scripts/summarize_ensemble_seeds.py` |

The refits reproduced the expected scores on the full validation split. XGBoost scored 0.680 to 0.681 against an expected 0.682, LightGBM 0.665 to 0.667 against 0.668, and CatBoost 0.656 to 0.660.

## Decision table

AUPRC on validation days 137 to 151:

| Seed | Tuned XGBoost | Log-odds stack | Difference |
|---|---|---|---|
| 42 | 0.6069 | 0.6260 | +0.0191 |
| 43 | 0.6079 | 0.6305 | +0.0226 |
| 44 | 0.6076 | 0.6281 | +0.0205 |
| **Mean** | **0.6075** | **0.6282** | **+0.0207** (SD 0.0018) |

The rule says the ensemble must beat tuned XGBoost by at least 0.01 AUPRC across 3 seeds. It can be read two ways, and both pass:

- **Mean reading:** the mean gain is +0.0207, so it passes.
- **Every-seed reading:** the smallest gain is +0.0191 (seed 42), so it passes.

## Every candidate, mean of 3 seeds

| Candidate | AUPRC | ROC-AUC | Fraud caught, top 1% | Fraud caught, top 5% | Fraud dollars, top 5% |
|---|---|---|---|---|---|
| XGBoost alone | 0.608 ± 0.001 | 0.921 | **28.3%** | 65.9% | 63.4% |
| LightGBM alone | 0.586 ± 0.002 | 0.913 | 27.7% | 63.7% | 59.9% |
| CatBoost alone | 0.575 ± 0.002 | 0.923 | 27.4% | 62.6% | 58.7% |
| Rank average | 0.620 ± 0.002 | 0.932 | 28.0% | 66.6% | 64.8% |
| Rank stack | 0.619 ± 0.002 | 0.933 | 28.1% | 66.4% | 64.5% |
| Log-odds average | 0.624 ± 0.002 | 0.932 | 28.1% | 67.3% | 65.0% |
| **Log-odds stack** | **0.628 ± 0.002** | **0.935** | 28.1% | **67.4%** | **65.5%** |

- **The log-odds stack was the best candidate on every seed.** Even the plain log-odds average, which fits nothing, beats XGBoost by +0.016.
- **The gain sits at the 5% review rate, not the 1% rate.** At 1% every candidate catches about 28% of fraud, close to the ceiling, and the stack (28.1%) is no better than XGBoost alone (28.3%). If the team keeps the 1% operating point from the October review, the stack's advantage there is nil. At 5% it catches about 1.5 points more fraud and 2.1 points more fraud dollars.
- **CatBoost carries the most weight** in the stack on every seed (0.44 to 0.46, against 0.29 to 0.31 for XGBoost and 0.13 for LightGBM). It is the weakest model alone, but its rankings differ most from the others (Spearman about 0.65 with XGBoost and 0.61 with LightGBM).
- **Tuning CatBoost helped the stack.** On seed 42 the stack scores 0.626, against 0.620 in October with the untuned CatBoost.

## Extra inputs

| Input | Included? | Result |
|---|---|---|
| MLP (focal loss, Oct #14) | Tested, seeds 42 to 44 | No gain. The stack with the MLP scores 0.628 ± 0.003, the same as without it (mean gain over XGBoost +0.0208, smallest +0.0188). The stacker gives the MLP a weight under 0.1, and a negative weight on seed 44 |
| FT-Transformer (Oct #15) | No | Its scores were made on Orator's Colab GPU and are not on this machine. It scored 0.471 alone, below the MLP |
| History features (Nov #10) | No | PR #84 found they lowered XGBoost AUPRC by 0.004, so they were not kept |

The MLP refits scored 0.533, 0.533 and 0.525 on the full validation split, slightly below the October 0.536 ± 0.008.

## Caveats

- **Half the validation window.** Every number above is on days 137 to 151 only, because the stack is fitted on days 122 to 136. On these rows tuned XGBoost scores 0.608, against 0.682 on the full validation split, so compare candidates with each other, not with full-validation numbers.
- **Optimistic for every candidate.** Hyperparameters and early stopping for the base models used validation, and so did the stacker's fit. The blind test (#72) is the unbiased check.
- **More to serve.** If the team picks the stack, serving needs all three models plus the stacker. The prediction pipeline in PR #88 currently serves XGBoost only.

## Files

- `results/ensemble_3seed_task12.json`: the decision table, both readings, and every candidate's metrics per seed, with and without the MLP
- `results/registry.jsonl`: one summary line (`task: "Nov #12 3-seed ensemble check (issue #70)"`)
- `scripts/summarize_ensemble_seeds.py`: builds the results file from the per-seed stack runs
- `reports/ensemble/seed<N>.json` and `seed<N>_mlp.json`: the per-seed stack runs. Not in git
