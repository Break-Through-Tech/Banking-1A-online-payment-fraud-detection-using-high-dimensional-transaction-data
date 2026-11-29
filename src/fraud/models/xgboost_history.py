"""Run the validation-only XGBoost history ablation for November Task #10."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import PARQUET_PATH, REPO_ROOT
from fraud.history import HISTORY_SET
from fraud.models import xgboost_baseline as xb
from fraud.split import ID_COL, TIME_COL, canonical_bytes, load_split

SEEDS = (42, 43, 44)
MIN_AUPRC_GAIN = 0.01
MAX_ROUNDS = 5000
EARLY_STOP = 100
METRICS = ("auprc", "roc_auc", "recall_at_1pct_review", "recall_at_5pct_review", "ks")
TASK = "Nov #10 history features"
TUNING_RESULT = REPO_ROOT / "results" / "xgboost_optuna_task8.json"


def load_train_valid(path, split_dir=None):
    """Read only rows selected by the frozen train and validation allowlists."""
    if not path.is_file():
        raise FileNotFoundError(f"Canonical parquet missing: {path}")
    train = load_split("train", split_dir)
    valid = load_split("valid", split_dir)
    ids = pd.Index(pd.concat([train, valid], ignore_index=True))
    if ids.has_duplicates or ids.hasnans or train.empty or valid.empty:
        raise ValueError("Expected nonempty, disjoint train and validation ID lists")

    frame = pd.read_parquet(path, engine="pyarrow", filters=[(ID_COL, "in", ids)])
    returned_ids = pd.Index(frame[ID_COL])
    if len(frame) != len(ids) or returned_ids.has_duplicates or not ids.isin(returned_ids).all():
        raise ValueError("Dataset must contain each frozen train/validation ID exactly once")
    if not np.isfinite(frame[TIME_COL].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Frozen train and validation rows must have finite timestamps")
    is_train = frame[ID_COL].isin(train)
    if frame.loc[is_train, TIME_COL].max() > frame.loc[~is_train, TIME_COL].min():
        raise ValueError("Expected chronological train and validation partitions")
    split = pd.Series(np.where(is_train, "train", "valid"), index=frame.index)
    # The full split fingerprint requires reading the sealed test manifest.
    digest = hashlib.sha256(canonical_bytes(train) + canonical_bytes(valid)).hexdigest()
    split.attrs["source"] = "chrono-v1-train-valid-" + digest[:10]
    return frame, split


def summarize(records):
    metrics = {
        variant: {
            run["seed"]: run["metrics"]["valid"]
            for run in records if run["feature_set"] == variant
        }
        for variant in ("fe_v2", HISTORY_SET)
    }
    paired = [
        {
            "seed": seed,
            "baseline_auprc": metrics["fe_v2"][seed]["auprc"],
            "history_auprc": metrics[HISTORY_SET][seed]["auprc"],
            "auprc_gain": metrics[HISTORY_SET][seed]["auprc"] - metrics["fe_v2"][seed]["auprc"],
        }
        for seed in SEEDS
    ]
    return {
        "model": "xgboost",
        "task": TASK,
        "split_id": records[0]["split_id"],
        "split_sizes": records[0]["split_sizes"],
        "refit_seeds": SEEDS,
        "max_rounds": MAX_ROUNDS,
        "early_stopping_rounds": EARLY_STOP,
        "paired_validation_auprc": paired,
        "mean_auprc_gain": float(np.mean([row["auprc_gain"] for row in paired])),
        "required_auprc_gain_per_seed": MIN_AUPRC_GAIN,
        "retain_for_final_model_consideration": all(
            row["auprc_gain"] >= MIN_AUPRC_GAIN or
            np.isclose(row["auprc_gain"], MIN_AUPRC_GAIN, rtol=0, atol=1e-12)
            for row in paired
        ),
        "refit_valid": {
            variant: {
                metric: {
                    "mean": float(np.mean([by_seed[seed][metric] for seed in SEEDS])),
                    "std": float(np.std([by_seed[seed][metric] for seed in SEEDS], ddof=1)),
                }
                for metric in METRICS
            }
            for variant, by_seed in metrics.items()
        },
        "runs": records,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PARQUET_PATH, help="Canonical merged Parquet")
    parser.add_argument("--registry", type=Path, help="Override results/registry.jsonl")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "xgboost_history_nov_task10.json")
    args = parser.parse_args(argv)

    frame, split = load_train_valid(args.data)
    tuned = json.loads(TUNING_RESULT.read_text(encoding="utf-8"))
    params = {**tuned["best_params"], "learning_rate": tuned["tuning_learning_rate"]}
    runtime = {name: version(name) for name in ("numpy", "pandas", "pyarrow", "scikit-learn", "xgboost")}
    records = []
    for seed in SEEDS:
        for variant in ("fe_v2", HISTORY_SET):
            booster, record, _ = xb.train_xgboost(
                frame, split, imbalance="none", params=params, num_boost_round=MAX_ROUNDS,
                early_stopping_rounds=EARLY_STOP, seed=seed, feature_set=variant,
            )
            del booster
            record["task"] = TASK
            record["data_file"] = args.data.name
            record["library_versions"] = runtime
            record["max_rounds"] = MAX_ROUNDS
            record["early_stopping_rounds"] = EARLY_STOP
            record["imbalance"] = f"scale_pos_weight={params['scale_pos_weight']:.2f} (tuned)"
            record["notes"] = f"Paired refit using Oct #8 trial {tuned['best_trial']}, validation only"
            del record["split_sizes"]["test"]
            xb.log_run(record, args.registry)
            records.append(record)
            print(f"{variant}, seed {seed}: validation AUPRC {record['metrics']['valid']['auprc']:.6f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = summarize(records)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Mean paired AUPRC gain: {result['mean_auprc_gain']:+.6f}")
    print(f"Retain for final model consideration: {result['retain_for_final_model_consideration']}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
