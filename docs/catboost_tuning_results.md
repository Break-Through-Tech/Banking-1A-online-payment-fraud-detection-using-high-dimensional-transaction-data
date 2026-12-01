# CatBoost Hyperparameter Tuning (October Task #11, November Task #8)

Owner: Leo · Issue #48 · Split `chrono-v1-c3eab22dc2` · Feature set `native_raw_all_v1` (432 features, 49 categorical) · Validation split only (blind test untouched)

**Result:** tuned CatBoost reaches **validation AUPRC 0.659 ± 0.002** over 3 seeds, up from 0.626 for the September #20 baseline. Tuning clearly helped (+0.033, far beyond the seed-to-seed spread), but CatBoost still trails tuned XGBoost (0.682) as a single model. Its main use now is as a stronger input to the ensemble (November Task #12).

## How the sweep worked

| Step | Setting |
|---|---|
| Search | Optuna TPE sampler (8 random start-up trials, seed 42), no pruning |
| Trials | **10 of the planned 30**, all completed, about 2 hours 56 minutes in total |
| Tuning data | 150,000 random training rows, the same budget as the XGBoost and LightGBM sweeps. Scored on all 85,044 validation rows |
| Per trial | Learning rate 0.1, up to 1,500 iterations, early stopping on validation AUPRC (patience 100) |
| Trial 0 | The September baseline settings, so the sweep had to beat them |
| Refit | Best settings retrained on all 420,066 training rows, seeds 42/43/44, up to 3,000 iterations, early stopping patience 200 |
| Code | `python -m fraud.models.catboost_tuning --trials 30` (SQLite storage, resumes if interrupted). `--trials 0 --refit-seeds ...` refits only |

**Why 10 trials, not 30.** CatBoost trials were much slower than XGBoost's: 3.5 minutes for the baseline settings, but up to 39 minutes for depth 8 to 10 (18 minutes on average). Thirty trials would have taken about 9 hours, more than twice the 4-hour budget for the sweep, so it stopped after 10. Each full-data refit at depth 10 then took 85 to 137 minutes.

Search space: `depth` 4–10, `l2_leaf_reg` 1–30 (log scale), `random_strength` 0.01–10 (log scale), `subsample` 0.5–1, and class weighting `scale_pos_weight = 27.4^p` with p from 0.3 to 1.

## Best configuration (trial 3)

| Parameter | Sept #20 baseline | Tuned |
|---|---|---|
| depth | 6 | **10** |
| l2_leaf_reg (L2) | 3 | **17.0** |
| random_strength | 1.0 | 0.043 |
| subsample | 0.8 | 0.59 |
| scale_pos_weight | 27.4 (full ratio) | **2.83** (p = 0.31) |
| learning_rate | 0.1 | 0.1 (fixed) |

On the 150,000-row tuning sample, trial 3 scored 0.602 against 0.570 for the baseline settings.

What the sweep suggests. These are patterns, not firm findings, because 10 trials is too few for an importance analysis:

- **Much less class weighting.** All four best trials used weights between 2.8 and 7.3 (p from 0.31 to 0.60). All five trials with p of 0.7 or more scored 0.584 or less. XGBoost tuning found the same thing, though it settled on a milder cut (15.7).
- **Stronger regularization.** The four best trials used L2 between 6 and 20, against 3 for the baseline.
- **Depth is less clear.** The best trials used depths 6, 8 and 10, so depth matters less than weighting and regularization here.

## Results on the validation split

| Model | AUPRC | ROC-AUC | Fraud caught, top 1% | Fraud caught, top 5% | KS |
|---|---|---|---|---|---|
| **CatBoost tuned (3 seeds)** | **0.659 ± 0.002** | **0.939** | 27.9% | **68.4%** | **0.736** |
| CatBoost, Sept #20 baseline (1 seed) | 0.626 | 0.932 | 27.4% | 66.5% | 0.714 |
| XGBoost tuned, Oct #8 (3 seeds) | 0.682 | 0.935 | 28.2% | 71.2% | 0.739 |
| LightGBM tuned, Oct #10 | 0.668 | | 28.1% | 69.8% | 0.728 |

Per seed:

| Seed | AUPRC | ROC-AUC | Top 5% | Best iteration | Refit time |
|---|---|---|---|---|---|
| 42 | 0.6604 | 0.938 | 68.4% | 1,739 | 85 min |
| 43 | 0.6592 | 0.937 | 68.8% | 1,833 | 99 min |
| 44 | 0.6559 | 0.941 | 68.0% | 1,460 | 137 min |

- **The gain is real, not noise.** +0.033 AUPRC is about 14 times the seed-to-seed spread (std 0.0023). It clears the 0.01 bar under both readings: the mean gain is 0.033, and the weakest seed (0.656) is still 0.030 above the baseline.
- **It does not catch tuned XGBoost.** CatBoost is 0.024 AUPRC and 2.8 points of top-5% recall behind. Since the October ensemble gave CatBoost the largest weight in the log-odds stack, the 3-seed ensemble check (Task #12) is where this gain matters.
- **The top 1% is at its ceiling**, as for every tree model: 851 reviews can catch at most 29.5% of the 2,884 validation frauds.
- **Dollar capture (seed 42):** top 1% catches 22% of fraud dollars, top 5% 64%, top 10% 82%, top 20% 90%.
- The refit took 85 minutes for seed 42 and 99 for seed 43. Seed 44's 137 minutes most likely reflects other load on the laptop rather than the model, since its best iteration was the lowest of the three.

## Caveats

- **Optimistic by design.** Hyperparameters and early stopping both used validation, so the validation score of the winner is slightly inflated. The November blind-test run is the unbiased check.
- **A short search.** With 10 trials the sampler had only just left its 8 random start-up trials, so a longer sweep (or a GPU) might find more. The 0.033 gain is a lower bound on what tuning can do.
- **Tuned on a 150k-row sample at learning rate 0.1.** A slower learning rate may add a little more, at the cost of even longer refits.
- **Slow and memory-heavy refits.** Depth-10 refits take 1.5 to 2.5 hours each on a laptop, and the first attempt at seed 43 died about an hour in (Nov 19). Close other programs and keep the machine awake during refits.

## Files

- `results/catboost_optuna_task11.json`: summary, best parameters, 3-seed refit metrics
- `results/catboost_optuna_task11_trials.csv`: every trial with parameters, score, best iteration and runtime
- `results/registry.jsonl`: the three refit runs (`task: "Oct #11 tuned (Nov Task 8)"`)
- `reports/catboost_tuned/valid_scores_seed{42,43,44}.parquet`: validation scores in the shared format (`fraud.scores`), for the ensemble. Not in git
