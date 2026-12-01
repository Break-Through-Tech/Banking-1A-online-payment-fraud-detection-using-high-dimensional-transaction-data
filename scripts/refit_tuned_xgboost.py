"""Refit Mohit's tuned XGBoost (Oct Task #8) with one seed to get validation
scores for the ensemble (#53). Reads the tuned settings from his committed
results file, so no Optuna database is needed. Logs to a scratch registry
inside reports/ so the shared registry is not duplicated.

    python scripts/refit_tuned_xgboost.py              # seed 42, writes reports/xgboost_tuned/
    python scripts/refit_tuned_xgboost.py --seed 43    # writes reports/xgboost_tuned/seed43/ (Nov Task 12)

With --seed, the scores are also saved in the shared Parquet format
(fraud.scores) as reports/xgboost_tuned/seed<N>/valid_scores.parquet.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fraud.models import xgboost_tuning as xt
from fraud.scores import save_scores
from fraud.split import load_split

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--seed", type=int, help="refit seed; default 42 written to reports/xgboost_tuned/")
args = p.parse_args()

params = json.loads(Path("results/xgboost_optuna_task8.json").read_text())["best_params"]
seed = 42 if args.seed is None else args.seed
out = Path("reports/xgboost_tuned") if args.seed is None else Path(f"reports/xgboost_tuned/seed{seed}")
out.mkdir(parents=True, exist_ok=True)
# One seed per call: refit saves scores only for the first seed in its list.
xt.refit(params, [seed], registry=Path("reports/xgboost_tuned") / "registry_rerun.jsonl", report_dir=out,
         notes="one-seed rerun for ensemble scores (Leo, #53)" if args.seed is None
         else f"seed {seed} rerun for the 3-seed ensemble check (Leo, Nov Task 12)")
print("Saved", out / "valid_scores.npy")

if args.seed is not None:
    # The .npy is in TransactionID order (the merged Parquet is sorted by it).
    ids = np.sort(load_split("valid").to_numpy())
    print("Saved", save_scores(ids, np.load(out / "valid_scores.npy"), out / "valid_scores.parquet"))
