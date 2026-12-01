"""
Freeze the serving calibrator and operating thresholds on validation (Nov Task 16, #74).

Run BEFORE the blind test is scored with the frozen model (#72), and commit its output, so
every setting the blind test uses is fixed, and timestamped on GitHub, before any frozen-model
test score exists.

    python scripts/freeze_operating_policy.py

What it does
------------
1. Verifies the frozen model file (#71) by SHA256.
2. Rebuilds fe_v2 preprocessing from TRAINING rows only with fraud.predict.fit_xgboost_preprocessor.
3. Scores validation with boosting rounds 0 to 1640 and checks parity against the scores saved
   with the model (reports/xgboost_tuned/valid_scores.npy). Any difference stops the run.
4. Fits ONE serving Platt calibrator on the full validation split with Mohit's method from
   fraud.thresholds.platt_crossfit (LogisticRegression(C=1e6) on the clipped log-odds of the
   score), applied with fraud.thresholds.apply_platt.
5. Sets thresholds on validation with fraud.thresholds.operating_point for 1% and 5% review,
   ranked by expected loss (primary) and by fraud probability (secondary), with the cost model
   in fraud.thresholds ($20 chargeback fee, $5 per review; placeholders until #68).
6. Writes results/operating_policy_task16.json and refuses to overwrite it.

Blind test: test IDs are read only to assert that none are loaded. No test row is read from the
Parquet, transformed or scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from fraud import thresholds
from fraud.config import PARQUET_PATH
from fraud.predict import fit_xgboost_preprocessor
from fraud.split import load_split, split_id

MODEL = Path("reports/xgboost_tuned/xgboost_tuned.json")
SAVED_VALID_SCORES = Path("reports/xgboost_tuned/valid_scores.npy")
OUT = Path("results/operating_policy_task16.json")

MODEL_SHA256 = "580E2A20FBF0F79E0FF2CABC3D8AEAA7F67D4058F1015C4FDDB949659A6C73A8"
ITERATION_RANGE = (0, 1641)  # best_iteration 1640; the file stores 1,741 rounds
FEATURE_SET = "fe_v2"
TRAIN_ROWS, VALID_ROWS = 420_066, 85_044
RATES = (0.01, 0.05)
STRATEGIES = ("expected_loss", "score")
PRIMARY = {"review_rate": 0.01, "strategy": "expected_loss"}
# Mohit's method on this model (calibrated by cross-fitting) gave $107.86 at the 1% budget.
EXPECTED_PRIMARY_THRESHOLD, THRESHOLD_TOLERANCE = 107.86, 5.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest().upper()


def read_rows(ids: pd.Series) -> pd.DataFrame:
    """Read exactly the given TransactionIDs from the Parquet, in file order."""
    rows = pd.read_parquet(PARQUET_PATH, engine="pyarrow", filters=[("TransactionID", "in", ids.tolist())])
    if len(rows) != len(ids) or not rows["TransactionID"].is_unique or not rows["TransactionID"].isin(ids).all():
        raise SystemExit("STOP: Parquet rows do not match the ID allowlist.")
    return rows


def fit_platt(score: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Mohit's Platt fit (fraud.thresholds.platt_crossfit), on the whole validation split."""
    s = np.clip(np.asarray(score, dtype=float), 1e-9, 1 - 1e-9)
    z = np.log(s / (1 - s)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6).fit(z, np.asarray(y).astype(int))
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"ERROR: {a.out} already exists; the frozen policy is never overwritten.")

    # 1. Frozen model
    digest = sha256(MODEL)
    if digest != MODEL_SHA256:
        raise SystemExit(f"STOP: model SHA256 {digest} does not match the freeze record on #71.")
    booster = xgb.Booster()
    booster.load_model(MODEL)
    print(f"Model SHA256 OK: {digest}")

    # 2. Train and validation rows only
    train_ids, valid_ids, test_ids = load_split("train"), load_split("valid"), set(load_split("test").astype(int))
    if (len(train_ids), len(valid_ids)) != (TRAIN_ROWS, VALID_ROWS):
        raise SystemExit("STOP: unexpected split sizes.")
    if test_ids & set(train_ids.astype(int)) or test_ids & set(valid_ids.astype(int)):
        raise SystemExit("STOP: test IDs overlap train or validation.")
    train, valid = read_rows(train_ids), read_rows(valid_ids)
    if test_ids & set(train["TransactionID"]) or test_ids & set(valid["TransactionID"]):
        raise SystemExit("STOP: a test row was loaded.")
    print(f"Rows read: train {len(train):,}, validation {len(valid):,}, test 0")

    pre = fit_xgboost_preprocessor(train, feature_set=FEATURE_SET)
    del train
    if list(booster.feature_names) != list(pre.feature_names):
        raise SystemExit("STOP: preprocessor feature names or order differ from the frozen booster.")

    # 3. Score validation and check parity
    valid = valid.sort_values("TransactionID").reset_index(drop=True)
    X = pre.transform(valid)
    score = booster.predict(xgb.DMatrix(X, enable_categorical=True), iteration_range=ITERATION_RANGE)
    saved = np.load(SAVED_VALID_SCORES)
    max_diff = float(np.abs(score - saved).max())
    if len(saved) != len(score) or max_diff > 0.0:
        raise SystemExit(f"STOP: validation parity failed (max abs diff {max_diff:.3e}).")
    print(f"Validation parity OK: {len(score):,} scores, max abs diff {max_diff:.1e}")

    y = valid["isFraud"].to_numpy().astype(int)
    amt = valid["TransactionAmt"].to_numpy(dtype=float)
    t = valid["TransactionDT"].to_numpy()
    days = float((t.max() - t.min()) / 86_400)

    # 4. One serving calibrator
    slope, intercept = fit_platt(score, y)
    p = thresholds.apply_platt(score, slope, intercept)
    cal = thresholds.calibration_table(y, p)
    print(f"Platt calibrator: slope {slope:.6f}, intercept {intercept:.6f}; "
          f"mean predicted {p.mean():.4f} vs observed {y.mean():.4f}")

    # 5. Thresholds on validation
    policies = []
    for strategy in STRATEGIES:
        for rate in RATES:
            op = thresholds.operating_point(y, p, amt, rate, strategy, days=days)
            order, _ = thresholds._ranking(strategy, p, amt)
            last = order[op["flagged"] - 1]
            policies.append({
                "review_rate": rate,
                "strategy": strategy,
                "serving_ranking": "expected_loss" if strategy == "expected_loss" else "probability",
                "threshold": op["threshold"],
                "threshold_units": "dollars of expected loss" if strategy == "expected_loss" else "calibrated probability",
                "raw_score_at_threshold": float(score[last]),
                "flag_rule": "flag when the ranking value is >= threshold",
                "validation": {k: v for k, v in op.items() if k not in ("strategy", "review_rate", "threshold")},
            })
            print(f"  {strategy:<13} {rate:.0%}: threshold {op['threshold']:.6g}  "
                  f"fraud $ {op['fraud_dollar_share']:.1%}  cases {op['recall']:.1%}  "
                  f"net savings ${op['savings_vs_no_model']:,.0f}  reviews/day {op['reviews_per_day']:.1f}")

    primary = next(x for x in policies if x["review_rate"] == PRIMARY["review_rate"]
                   and x["strategy"] == PRIMARY["strategy"])
    if abs(primary["threshold"] - EXPECTED_PRIMARY_THRESHOLD) > THRESHOLD_TOLERANCE:
        raise SystemExit(f"STOP: 1% expected-loss threshold ${primary['threshold']:.2f} is far from "
                         f"${EXPECTED_PRIMARY_THRESHOLD} (Mohit's method on this model).")
    print(f"Primary threshold check OK: ${primary['threshold']:.2f} vs ${EXPECTED_PRIMARY_THRESHOLD} expected")

    record = {
        "task": "Nov Task 16 operating policy, frozen on validation before the blind test (#74, #72)",
        "model": {"file": MODEL.as_posix(), "sha256": digest, "freeze_record": "issue #71",
                  "seed": 42, "feature_set": FEATURE_SET, "iteration_range": list(ITERATION_RANGE),
                  "xgboost_version": xgb.__version__},
        "split_id": split_id(),
        "fitted_on": {"preprocessing": f"train split ({TRAIN_ROWS:,} rows)",
                      "calibrator_and_thresholds": f"full validation split ({VALID_ROWS:,} rows, {days:.2f} days)"},
        "preprocessing": {"builder": "fraud.predict.fit_xgboost_preprocessor", "n_features": len(pre.feature_names),
                          "n_categorical": len(pre.category_levels),
                          "validation_parity_max_abs_diff": max_diff},
        "calibration": {"method": "platt", "slope": slope, "intercept": intercept,
                        "fit": "LogisticRegression(C=1e6) on logit(clip(score, 1e-9, 1-1e-9)), as in "
                               "fraud.thresholds.platt_crossfit; apply with fraud.thresholds.apply_platt",
                        "validation_mean_predicted": float(p.mean()), "validation_fraud_rate": float(y.mean()),
                        "validation_deciles": cal.reset_index().to_dict(orient="records")},
        "costs": {"chargeback_fee": thresholds.CHARGEBACK_FEE, "review_cost": thresholds.REVIEW_COST,
                  "status": "placeholders until advisor sign-off (#68)"},
        "primary_policy": PRIMARY,
        "policies": policies,
        "notes": "Every setting here was fixed on train and validation only. The blind test must use these "
                 "values unchanged. An untuned baseline XGBoost (PR #100) was scored on the blind test on "
                 "Dec 1 before this freeze; nothing in this file used its results.",
        "git_commit_at_run": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(record, indent=2))
    print("Saved", a.out)


if __name__ == "__main__":
    main()
