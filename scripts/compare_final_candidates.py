"""
Compare the two final-model candidates on the business operating point (Nov Task 13, #71).

Task 12 (#70) compared tuned XGBoost and the log-odds stack (XGBoost + LightGBM +
CatBoost) on AUPRC and on fraud cases caught when ranking by probability. The
business objective in docs/threshold_calibration.md is different: at the primary
1% review budget, rank by expected loss (calibrated probability x (amount + $20))
and maximize net savings. This script compares the two candidates on that metric.

    python scripts/compare_final_candidates.py

Method
------
* Rows: validation days 137 to 151 only (the judge half, 41,348 rows). The stack
  was fitted on days 122 to 136, so its scores there are in-sample.
* Scores: the saved validation scores of each seed (42, 43, 44). Tuned XGBoost
  comes from the same files the stack used as inputs (reports/ensemble/seedNN.json).
* Calibration: both models are calibrated the same way inside the judge half with
  fraud.thresholds.platt_crossfit (fit on one half by time, apply to the other, and
  the reverse), as Mohit did for XGBoost.
* Operating points: fraud.thresholds.operating_point at 1% and 5% review, ranking
  by expected loss and by score, days = 15. Mohit's functions are used unchanged.
* Paired bootstrap at 1% with expected-loss ranking: 1,000 resamples of judge-half
  rows (seed 0), both models on the same resample, calibrated probabilities held
  fixed. 95% interval of stack minus XGBoost for net savings and fraud dollars caught.

Decision rule (written before the numbers were seen)
----------------------------------------------------
* The stack is clearly better only if its 1% expected-loss net savings are higher
  than tuned XGBoost's in all 3 seeds AND the bootstrap 95% interval of the
  difference is above zero in all 3 seeds.
* Otherwise it is a tie or worse at the operating point, and tuned XGBoost is the
  final model (simpler, explainable with SHAP, already wired into calibration and
  serving), with the stack as runner-up.

Checks
------
* The validation data match docs/threshold_calibration.md exactly: 85,044 rows,
  2,884 frauds, $459,845 of fraud.
* Seed 42 XGBoost scores match the scores saved with that model
  (reports/xgboost_tuned/valid_scores.npy).
* Mohit's own method (calibrate on the full validation window, report the second
  half at 1% expected loss) lands close to his saved stability table
  (results/oct_analysis/threshold_stability_expected_loss.csv): threshold within $3
  and fraud-dollar share within 3 points. Not exact, because the local seed 42
  model is the Nov 3 rerun (AUPRC 0.6801), not Mohit's Oct 20 run (0.6824). The
  stack was built on the same Nov 3 scores, so the two candidates are comparable.
* The judge half has 41,348 rows in every seed, contains no test IDs, and the
  saved judge-half AUPRC of both candidates is reproduced.

The blind test split is never used: its IDs are read only to assert they are absent.
Nothing is appended to results/registry.jsonl (this analyses saved scores, it is
not a training run).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud import thresholds
from fraud.split import load_split, split_id

DATA = Path("data/train_merged_v1.parquet")
ENSEMBLE_DIR = Path("reports/ensemble")
SAVED_NPY = Path("reports/xgboost_tuned/valid_scores.npy")
MOHIT_STABILITY = Path("results/oct_analysis/threshold_stability_expected_loss.csv")
OUT = Path("results/final_model_comparison_task13.json")

SEEDS = (42, 43, 44)
STACK_COL = "logodds_stack"
JUDGE_FIRST_DAY = 137
JUDGE_ROWS = 41_348
JUDGE_DAYS = 15
RATES = (0.01, 0.05)
STRATEGIES = ("expected_loss", "score")
N_BOOT = 1_000
BOOT_SEED = 0

# Validation totals in docs/threshold_calibration.md
DOC_ROWS, DOC_FRAUDS, DOC_FRAUD_DOLLARS = 85_044, 2_884, 459_845
# Tolerance for Mohit's method on the Nov 3 rerun against his Oct 20 saved table
TOL_THRESHOLD, TOL_DOLLAR_SHARE = 3.0, 0.03
# Validation AUPRC of tuned XGBoost seed 42: Mohit's run (results/registry.jsonl, Oct 20)
MOHIT_SEED42_AUPRC = 0.6824

RULE = ("The stack is clearly better only if its 1% expected-loss net savings are higher "
        "than tuned XGBoost's in all 3 seeds and the bootstrap 95% interval of the difference "
        "is above zero in all 3 seeds. Otherwise tuned XGBoost is the final model and the "
        "stack is the runner-up.")


def load_valid() -> pd.DataFrame:
    """Validation rows (label, amount, time, day) in TransactionID order.

    Day 0 is the first training transaction; only train and validation rows are
    read, so no test row is inspected.
    """
    train_ids, valid_ids = load_split("train"), load_split("valid")
    df = pd.read_parquet(DATA, columns=["TransactionID", "TransactionDT", "isFraud", "TransactionAmt"])
    df = df[df["TransactionID"].isin(train_ids) | df["TransactionID"].isin(valid_ids)]
    t0 = df.loc[df["TransactionID"].isin(train_ids), "TransactionDT"].min()
    valid = df[df["TransactionID"].isin(valid_ids)].copy()
    valid["day"] = (valid["TransactionDT"] - t0) // 86_400
    valid = valid.sort_values("TransactionID").set_index("TransactionID")
    assert valid["day"].between(122, 151).all(), "validation rows outside days 122-151"
    return valid


def scores_by_id(path: Path, col: str, ids: pd.Index) -> np.ndarray:
    frame = pd.read_parquet(path).set_index("TransactionID")[col]
    missing = ids.difference(frame.index)
    if len(missing):
        raise SystemExit(f"ERROR: {path} is missing {len(missing)} validation rows.")
    return frame.reindex(ids).to_numpy(dtype=float)


def check_against_mohit(valid: pd.DataFrame, xgb42: np.ndarray) -> dict:
    """Same data as Mohit, same saved seed 42 scores, and his method lands close to his table."""
    y = valid["isFraud"].to_numpy()
    amt = valid["TransactionAmt"].to_numpy(dtype=float)
    t = valid["TransactionDT"].to_numpy()
    totals = (len(y), int(y.sum()), round(float((amt * y).sum())))
    if totals != (DOC_ROWS, DOC_FRAUDS, DOC_FRAUD_DOLLARS):
        raise SystemExit(f"STOP: validation totals {totals} differ from Mohit's doc "
                         f"{(DOC_ROWS, DOC_FRAUDS, DOC_FRAUD_DOLLARS)}.")

    npy = np.load(SAVED_NPY)
    same_scores = bool(len(npy) == len(xgb42) and np.allclose(npy, xgb42, atol=1e-5))
    if not same_scores:
        raise SystemExit(f"STOP: seed 42 XGBoost scores do not match {SAVED_NPY}.")

    p = thresholds.platt_crossfit(xgb42, y, t)
    stab = thresholds.threshold_stability(y, p, amt, t, rates=(0.01,), strategy="expected_loss")
    mine = stab[stab["window"] == "second half"].iloc[0]
    his = pd.read_csv(MOHIT_STABILITY)
    his = his[(his["window"] == "second half") & (his["review_rate"] == 0.01)].iloc[0]
    out = {"validation_totals_match_doc": True,
           "seed42_scores_match_saved_npy": same_scores,
           "seed42_auprc_local_nov3_rerun": float(average_precision_score(y, xgb42)),
           "seed42_auprc_mohit_oct20": MOHIT_SEED42_AUPRC,
           "second_half_1pct_expected_loss": {
               "threshold_local": float(mine["threshold"]), "threshold_mohit": float(his["threshold"]),
               "fraud_dollar_share_local": float(mine["fraud_dollar_share"]),
               "fraud_dollar_share_mohit": float(his["fraud_dollar_share"])},
           "tolerance": {"threshold_dollars": TOL_THRESHOLD, "fraud_dollar_share": TOL_DOLLAR_SHARE}}
    print(f"Data totals match Mohit's doc: {totals}")
    print(f"Seed 42 AUPRC: local Nov 3 rerun {out['seed42_auprc_local_nov3_rerun']:.4f}, "
          f"Mohit Oct 20 {MOHIT_SEED42_AUPRC:.4f}")
    print(f"Mohit check (second half, 1% expected loss): threshold ${mine['threshold']:.2f} vs ${his['threshold']:.2f}, "
          f"fraud dollars {mine['fraud_dollar_share']:.1%} vs {his['fraud_dollar_share']:.1%}")
    if abs(mine["threshold"] - his["threshold"]) > TOL_THRESHOLD or \
            abs(mine["fraud_dollar_share"] - his["fraud_dollar_share"]) > TOL_DOLLAR_SHARE:
        raise SystemExit("STOP: Mohit's method is not close to his saved stability table.")
    return out


def bootstrap(y, amt, p_xgb, p_stack, rng) -> dict:
    n = len(y)
    d_sav, d_dol = np.empty(N_BOOT), np.empty(N_BOOT)
    for b in range(N_BOOT):
        i = rng.integers(0, n, n)
        a = thresholds.operating_point(y[i], p_xgb[i], amt[i], 0.01, "expected_loss")
        s = thresholds.operating_point(y[i], p_stack[i], amt[i], 0.01, "expected_loss")
        d_sav[b] = s["savings_vs_no_model"] - a["savings_vs_no_model"]
        d_dol[b] = s["fraud_dollars_caught"] - a["fraud_dollars_caught"]

    def summary(d):
        lo, hi = np.percentile(d, [2.5, 97.5])
        return {"mean": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
                "share_of_resamples_stack_ahead": float((d > 0).mean())}

    return {"net_savings_diff": summary(d_sav), "fraud_dollars_caught_diff": summary(d_dol)}


def compare_seed(seed: int, valid: pd.DataFrame, test_ids: set) -> dict:
    info = json.loads((ENSEMBLE_DIR / f"seed{seed}.json").read_text())
    ids = valid.index
    xgb = scores_by_id(Path(info["inputs"]["xgb"]), "score", ids)
    stack = scores_by_id(ENSEMBLE_DIR / f"seed{seed}" / "valid_scores.parquet", STACK_COL, ids)

    judge = (valid["day"] >= JUDGE_FIRST_DAY).to_numpy()
    rows = valid[judge]
    if len(rows) != JUDGE_ROWS:
        raise SystemExit(f"STOP: seed {seed} judge half has {len(rows)} rows, expected {JUDGE_ROWS}.")
    if test_ids.intersection(rows.index):
        raise SystemExit("STOP: a test ID is in the judge half.")
    y = rows["isFraud"].to_numpy().astype(int)
    amt = rows["TransactionAmt"].to_numpy(dtype=float)
    t = rows["TransactionDT"].to_numpy()
    xgb, stack = xgb[judge], stack[judge]

    saved = info["metrics"]["judge_half"]
    auprc = {"xgb": float(average_precision_score(y, xgb)), "stack": float(average_precision_score(y, stack))}
    for name, key in (("xgb", "xgb"), ("stack", STACK_COL)):
        if abs(auprc[name] - saved[key]["auprc"]) > 5e-5:
            raise SystemExit(f"STOP: seed {seed} {name} AUPRC {auprc[name]:.5f} != saved {saved[key]['auprc']:.5f}.")

    p = {"xgb": thresholds.platt_crossfit(xgb, y, t), "stack": thresholds.platt_crossfit(stack, y, t)}
    ops = {m: [thresholds.operating_point(y, p[m], amt, r, s, days=JUDGE_DAYS) for s in STRATEGIES for r in RATES]
           for m in p}

    def primary(m):
        return next(o for o in ops[m] if o["review_rate"] == 0.01 and o["strategy"] == "expected_loss")

    diff = {"net_savings": primary("stack")["savings_vs_no_model"] - primary("xgb")["savings_vs_no_model"],
            "fraud_dollars_caught": primary("stack")["fraud_dollars_caught"] - primary("xgb")["fraud_dollars_caught"]}
    boot = bootstrap(y, amt, p["xgb"], p["stack"], np.random.default_rng(BOOT_SEED))
    print(f"seed {seed}: 1% expected loss net savings  xgb ${primary('xgb')['savings_vs_no_model']:,.0f}  "
          f"stack ${primary('stack')['savings_vs_no_model']:,.0f}  diff ${diff['net_savings']:,.0f}  "
          f"95% CI [${boot['net_savings_diff']['ci95_low']:,.0f}, ${boot['net_savings_diff']['ci95_high']:,.0f}]")
    return {"inputs": {"xgb": info["inputs"]["xgb"], "stack": f"{ENSEMBLE_DIR.as_posix()}/seed{seed}/valid_scores.parquet"},
            "judge_rows": int(len(rows)), "judge_frauds": int(y.sum()), "judge_fraud_dollars": float((amt * y).sum()),
            "auprc": auprc, "operating_points": ops, "primary_diff_stack_minus_xgb": diff, "bootstrap": boot}


def means(per_seed: dict) -> list:
    keys = ("precision", "recall", "fpr", "fraud_caught", "fraud_dollars_caught", "fraud_dollar_share",
            "savings_vs_no_model", "threshold")
    out = []
    for model in ("xgb", "stack"):
        for s in STRATEGIES:
            for r in RATES:
                pts = [next(o for o in per_seed[seed]["operating_points"][model]
                            if o["strategy"] == s and o["review_rate"] == r) for seed in SEEDS]
                out.append({"model": model, "strategy": s, "review_rate": r,
                            **{k: float(np.mean([o[k] for o in pts])) for k in keys}})
    return out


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
        raise SystemExit(f"ERROR: {a.out} already exists; results files are never overwritten.")

    valid = load_valid()
    print(f"Validation rows: {len(valid):,} (split {split_id()})")
    test_ids = set(load_split("test").astype(int))

    xgb42 = scores_by_id(Path(json.loads((ENSEMBLE_DIR / "seed42.json").read_text())["inputs"]["xgb"]),
                         "score", valid.index)
    mohit = check_against_mohit(valid, xgb42)

    per_seed = {s: compare_seed(s, valid, test_ids) for s in SEEDS}

    higher_all = all(per_seed[s]["primary_diff_stack_minus_xgb"]["net_savings"] > 0 for s in SEEDS)
    ci_above_all = all(per_seed[s]["bootstrap"]["net_savings_diff"]["ci95_low"] > 0 for s in SEEDS)
    stack_wins = higher_all and ci_above_all
    verdict = {"stack_higher_net_savings_all_seeds": higher_all,
               "ci_above_zero_all_seeds": ci_above_all,
               "final_model": "logodds_stack" if stack_wins else "tuned_xgboost",
               "runner_up": "tuned_xgboost" if stack_wins else "logodds_stack"}
    print(f"\nVerdict: final = {verdict['final_model']}, runner-up = {verdict['runner_up']} "
          f"(stack higher in all seeds: {higher_all}; CI above zero in all seeds: {ci_above_all})")

    record = {"task": "Nov Task 13 final-model comparison on the business operating point (#71)",
              "split_id": split_id(),
              "window": f"validation days {JUDGE_FIRST_DAY}-151 (judge half), {JUDGE_DAYS} days",
              "cost_model": {"chargeback_fee": thresholds.CHARGEBACK_FEE, "review_cost": thresholds.REVIEW_COST},
              "calibration": "fraud.thresholds.platt_crossfit within the judge half, both models",
              "bootstrap": {"resamples": N_BOOT, "seed": BOOT_SEED, "rate": 0.01, "strategy": "expected_loss"},
              "rule": RULE,
              "mohit_check": mohit,
              "per_seed": {str(s): v for s, v in per_seed.items()},
              "means_over_seeds": means(per_seed),
              "verdict": verdict,
              "git_commit": git_commit(),
              "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(record, indent=2))
    print("Saved", a.out)


if __name__ == "__main__":
    main()
