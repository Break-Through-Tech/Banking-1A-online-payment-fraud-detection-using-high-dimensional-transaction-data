"""Refit Orator's tuned LightGBM (Oct Task #10) with one seed to get validation
scores for the ensemble (#53). Reuses his feature preparation and final-training
functions unchanged; the tuned settings come from a JSON file given on the
command line, because results/lightgbm_optuna_task10.json stores only metrics.

    python scripts/refit_tuned_lightgbm.py reports/lgbm_best_params.json
    python scripts/refit_tuned_lightgbm.py reports/lgbm_best_params.json --seed 43   # Nov Task 12

Without --seed the run uses seed 42 and writes reports/lightgbm_tuned/valid_scores.parquet.
With --seed N it writes reports/lightgbm_tuned/valid_scores_seed<N>.parquet.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from fraud.models.lightgbm_baseline import prepare_native_features
from fraud.models.lightgbm_tuning import train_final_model
from fraud.split import load_split

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("params", type=Path, help="JSON file with the tuned LightGBM settings")
p.add_argument("--seed", type=int, help="refit seed; default 42 written to valid_scores.parquet")
args = p.parse_args()
seed = 42 if args.seed is None else args.seed

params = json.loads(args.params.read_text())
df = pd.read_parquet("data/train_merged_v1.parquet")
train = df[df["TransactionID"].isin(load_split("train"))]
valid = df[df["TransactionID"].isin(load_split("valid"))].sort_values("TransactionID")
del df

X_train, (X_valid,), _, _, categorical_cols = prepare_native_features(train, [valid])
print(f"Features: {X_train.shape[1]} ({len(categorical_cols)} categorical)")

model, scores, used = train_final_model(
    X_train, train["isFraud"].to_numpy(), X_valid, valid["isFraud"].to_numpy(),
    categorical_cols, params, seed=seed,
)
print(f"Seed {seed} validation AUPRC: {average_precision_score(valid['isFraud'], scores):.4f} "
      f"(Orator's refined run: 0.6683)")

out = Path("reports/lightgbm_tuned")
out.mkdir(parents=True, exist_ok=True)
name = "valid_scores.parquet" if args.seed is None else f"valid_scores_seed{seed}.parquet"
pd.DataFrame({"TransactionID": valid["TransactionID"].to_numpy(), "score": scores}).to_parquet(
    out / name, index=False)
print("Saved", out / name)
