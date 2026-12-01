"""
Score the sealed blind test ONCE with the frozen model and the frozen operating policy
(Nov Task 14, #72).

    New-Item -ItemType Directory -Force reports\\blind_test | Out-Null
    python scripts/score_blind_test.py 2>&1 | Tee-Object -FilePath reports\\blind_test\\run_log.txt

Two phases
----------
1. SCORE (runs at most once). Refuses to start if reports/blind_test/test_scores.parquet or
   results/blind_test_task14.json exists. Before reading any test row it re-verifies:
     - the model file's SHA256 against the freeze record (#71) and the frozen policy,
     - that results/operating_policy_task16.json is byte-for-byte the version in commit e60f98c,
       and that this commit is on GitHub (origin/feat/blind-test),
     - validation parity: preprocessing rebuilt from train rows reproduces the saved validation
       scores exactly.
   Then it loads the 85,430 test rows by splits/test_ids.csv, checks days 152 to 182 and no
   overlap with train or validation, scores them once with boosting rounds 0 to 1640, applies the
   frozen Platt calibrator, and saves reports/blind_test/test_scores.parquet (local only, never
   committed) BEFORE computing any metric.

2. REPORT (reads only the saved scores). Computes fraud.evaluation.evaluate, the dollar capture
   table, and what each frozen threshold did on the test rows (flag rule: ranking value >=
   threshold, so the realized review rate can drift from 1% or 5%). Writes the figures to
   docs/figures/november/blind_test/, results/blind_test_task14.json with validation side by
   side, and appends one registry line.

If a metric or figure has a bug after scoring, fix it and rerun only the report:

    python scripts/score_blind_test.py --report-only

--report-only never scores. It refuses to overwrite results/blind_test_task14.json once that file
is committed, and it never appends a second registry line. Nothing here fits, tunes or chooses
anything on test rows: the model, preprocessing, calibrator, thresholds and costs all come from
train and validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
import xgboost as xgb  # noqa: E402

from fraud import plots, thresholds  # noqa: E402
from fraud.config import PARQUET_PATH  # noqa: E402
from fraud.evaluation import evaluate  # noqa: E402
from fraud.predict import fit_xgboost_preprocessor  # noqa: E402
from fraud.split import load_split, split_id  # noqa: E402

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

MODEL = Path("reports/xgboost_tuned/xgboost_tuned.json")
SAVED_VALID_SCORES = Path("reports/xgboost_tuned/valid_scores.npy")
POLICY = Path("results/operating_policy_task16.json")
POLICY_COMMIT = "e60f98c"
POLICY_REMOTE_BRANCH = "origin/feat/blind-test"
SCORES = Path("reports/blind_test/test_scores.parquet")
RESULTS = Path("results/blind_test_task14.json")
REGISTRY = Path("results/registry.jsonl")
FIG_DIR = Path("docs/figures/november/blind_test")

MODEL_SHA256 = "580E2A20FBF0F79E0FF2CABC3D8AEAA7F67D4058F1015C4FDDB949659A6C73A8"
TRAIN_ROWS, VALID_ROWS, TEST_ROWS = 420_066, 85_044, 85_430
TEST_DAYS = (152, 182)
REGISTRY_TASK = "Nov #14 blind test"


# --------------------------------------------------------------------------- helpers

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest().upper()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()


def read_rows(ids: pd.Series) -> pd.DataFrame:
    """Read exactly the given TransactionIDs from the Parquet, in file order."""
    rows = pd.read_parquet(PARQUET_PATH, engine="pyarrow", filters=[("TransactionID", "in", ids.tolist())])
    if len(rows) != len(ids) or not rows["TransactionID"].is_unique or not rows["TransactionID"].isin(ids).all():
        raise SystemExit("STOP: Parquet rows do not match the ID allowlist.")
    return rows


def load_policy() -> dict:
    """The frozen policy, checked against the pushed commit."""
    text = POLICY.read_text(encoding="utf-8").replace("\r\n", "\n")
    committed = git("show", f"{POLICY_COMMIT}:{POLICY.as_posix()}").replace("\r\n", "\n")
    if text.strip() != committed.strip():
        raise SystemExit(f"STOP: {POLICY} differs from the version frozen in commit {POLICY_COMMIT}.")
    if POLICY_REMOTE_BRANCH not in git("branch", "-r", "--contains", POLICY_COMMIT).split():
        raise SystemExit(f"STOP: commit {POLICY_COMMIT} is not on {POLICY_REMOTE_BRANCH}.")
    policy = json.loads(text)
    if policy["model"]["sha256"] != MODEL_SHA256:
        raise SystemExit("STOP: the frozen policy names a different model.")
    return policy


def apply_policy(y, probability, amount, pol: dict, days: float) -> dict:
    """What one frozen threshold did on a set of rows (flag rule: value >= threshold)."""
    y = np.asarray(y).astype(int)
    amount = np.asarray(amount, dtype=float)
    value = (thresholds.expected_loss(probability, amount, thresholds.CHARGEBACK_FEE)
             if pol["serving_ranking"] == "expected_loss" else probability)
    flagged = value >= pol["threshold"]
    k = int(flagged.sum())
    tp, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
    fn, tn = int((~flagged & (y == 1)).sum()), int((~flagged & (y == 0)).sum())
    fraud_dollars = float((amount * y).sum())
    caught = float((amount * y)[flagged].sum())
    missed_cost = float(((amount + thresholds.CHARGEBACK_FEE) * y)[~flagged].sum())
    no_model_cost = float(((amount + thresholds.CHARGEBACK_FEE) * y).sum())
    return {
        "target_review_rate": pol["review_rate"], "strategy": pol["strategy"], "threshold": pol["threshold"],
        "flagged": k, "realized_review_rate": k / len(y), "reviews_per_day": k / days,
        "precision": tp / k if k else 0.0, "recall": tp / max(int(y.sum()), 1), "fpr": fp / max(fp + tn, 1),
        "fraud_caught": tp, "fraud_missed": fn,
        "fraud_dollars_caught": caught, "fraud_dollar_share": caught / max(fraud_dollars, 1e-9),
        "review_cost": thresholds.REVIEW_COST * k, "missed_fraud_cost": missed_cost,
        "savings_vs_no_model": no_model_cost - missed_cost - thresholds.REVIEW_COST * k,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


# --------------------------------------------------------------------------- phase 1

def score_once(policy: dict) -> None:
    booster = xgb.Booster()
    booster.load_model(MODEL)
    iteration_range = tuple(policy["model"]["iteration_range"])
    cal = policy["calibration"]

    train_ids, valid_ids, test_ids = load_split("train"), load_split("valid"), load_split("test")
    if (len(train_ids), len(valid_ids), len(test_ids)) != (TRAIN_ROWS, VALID_ROWS, TEST_ROWS):
        raise SystemExit("STOP: unexpected split sizes.")
    t_set, v_set, s_set = set(train_ids.astype(int)), set(valid_ids.astype(int)), set(test_ids.astype(int))
    if s_set & t_set or s_set & v_set or t_set & v_set:
        raise SystemExit("STOP: split ID lists overlap.")

    # Preprocessing from train rows only, then validation parity, before any test row is read.
    train = read_rows(train_ids)
    t0 = train["TransactionDT"].min()
    pre = fit_xgboost_preprocessor(train, feature_set=policy["model"]["feature_set"])
    del train
    if list(booster.feature_names) != list(pre.feature_names):
        raise SystemExit("STOP: preprocessor features differ from the frozen booster.")
    valid = read_rows(valid_ids).sort_values("TransactionID").reset_index(drop=True)
    v_score = booster.predict(xgb.DMatrix(pre.transform(valid), enable_categorical=True),
                              iteration_range=iteration_range)
    saved = np.load(SAVED_VALID_SCORES)
    if len(saved) != len(v_score) or float(np.abs(v_score - saved).max()) > 0.0:
        raise SystemExit("STOP: validation parity failed. The blind test was NOT read.")
    print(f"Validation parity OK: {len(v_score):,} scores identical to the frozen model's saved scores")
    del valid

    # The one read of the blind test.
    print("Reading the blind test rows now (first and only time for the frozen model)...")
    test = read_rows(test_ids).sort_values("TransactionID").reset_index(drop=True)
    day = (test["TransactionDT"] - t0) // 86_400
    if len(test) != TEST_ROWS or day.min() < TEST_DAYS[0] or day.max() > TEST_DAYS[1]:
        raise SystemExit(f"STOP: test rows {len(test):,}, days {day.min()}-{day.max()} are not as frozen.")
    print(f"Test rows: {len(test):,}, days {day.min()} to {day.max()}, no overlap with train or validation")

    score = booster.predict(xgb.DMatrix(pre.transform(test), enable_categorical=True),
                            iteration_range=iteration_range)
    probability = thresholds.apply_platt(score, cal["slope"], cal["intercept"])
    amount = test["TransactionAmt"].to_numpy(dtype=float)
    out = pd.DataFrame({
        "TransactionID": test["TransactionID"].to_numpy(),
        "TransactionDT": test["TransactionDT"].to_numpy(),
        "isFraud": test["isFraud"].to_numpy().astype(int),
        "TransactionAmt": amount,
        "score": score,
        "probability": probability,
        "expected_loss": thresholds.expected_loss(probability, amount, thresholds.CHARGEBACK_FEE),
    })
    if not np.isfinite(out[["score", "probability", "expected_loss"]].to_numpy()).all():
        raise SystemExit("STOP: non-finite test scores.")
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(SCORES, index=False)
    meta = {"scored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_sha256": MODEL_SHA256, "policy_commit": POLICY_COMMIT, "iteration_range": list(iteration_range),
            "rows": len(out), "git_commit": git("rev-parse", "--short", "HEAD")}
    SCORES.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {SCORES} ({len(out):,} rows). Scoring is done; everything below reads this file.")


# --------------------------------------------------------------------------- phase 2

def report(policy: dict) -> dict:
    scores = pd.read_parquet(SCORES)
    meta = json.loads(SCORES.with_suffix(".json").read_text())
    y = scores["isFraud"].to_numpy().astype(int)
    amount = scores["TransactionAmt"].to_numpy(dtype=float)
    p = scores["probability"].to_numpy()
    t = scores["TransactionDT"].to_numpy()
    days = float((t.max() - t.min()) / 86_400)

    prob_1pct = next(x for x in policy["policies"] if x["strategy"] == "score" and x["review_rate"] == 0.01)
    metrics = evaluate(y, p, amount=amount, threshold=prob_1pct["threshold"])
    frozen = [apply_policy(y, p, amount, pol, days) for pol in policy["policies"]]

    # Validation side by side (same model, same calibrator, from the frozen policy file).
    valid_side = {f"{pol['strategy']}_{int(pol['review_rate'] * 100)}pct": pol["validation"]
                  for pol in policy["policies"]}

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plots.plot_precision_recall(y, p, ax=ax, name=f"Blind test (AUPRC {metrics['auprc']:.3f})")
    ax.set_title("Frozen XGBoost on the blind test, days 152 to 182")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "precision_recall_curve.png", dpi=200)
    plt.close(fig)

    el = [f for f in frozen if f["strategy"] == "expected_loss"]
    fig, axes = plt.subplots(1, len(el), figsize=(5 * len(el), 4.2))
    for ax, f in zip(np.atleast_1d(axes), el):
        c = f["confusion"]
        plots.plot_confusion_matrix(counts=np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]]), ax=ax)
        ax.set_title(f"{int(f['target_review_rate'] * 100)}% budget, expected loss >= ${f['threshold']:.2f}\n"
                     f"realized review rate {f['realized_review_rate']:.2%}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices_frozen_thresholds.png", dpi=200)
    plt.close(fig)
    plots.plot_dollar_capture_table(metrics["dollar_capture"], FIG_DIR)

    primary = next(f for f in frozen if f["strategy"] == "expected_loss" and f["target_review_rate"] == 0.01)
    record = {
        "task": "Nov Task 14 blind test, frozen model scored once (#72)",
        "model": policy["model"], "split_id": split_id(), "test_rows": len(scores), "test_days": list(TEST_DAYS),
        "test_frauds": int(y.sum()), "test_fraud_dollars": float((amount * y).sum()), "test_span_days": days,
        "policy_file": POLICY.as_posix(), "policy_commit": POLICY_COMMIT,
        "scored_utc": meta["scored_utc"], "scored_at_commit": meta["git_commit"],
        "headline": {"auprc": metrics["auprc"], "roc_auc": metrics["roc_auc"],
                     "recall_at_1pct_review": metrics["recall_at_1pct_review"],
                     "recall_at_5pct_review": metrics["recall_at_5pct_review"],
                     "primary_policy_threshold": primary["threshold"],
                     "primary_policy_fraud_dollar_share": primary["fraud_dollar_share"],
                     "primary_policy_realized_review_rate": primary["realized_review_rate"],
                     "primary_policy_net_savings": primary["savings_vs_no_model"]},
        "metrics": metrics,
        "frozen_thresholds_on_test": frozen,
        "frozen_thresholds_on_validation": valid_side,
        "costs": policy["costs"],
        "figures": sorted(png.as_posix() for png in FIG_DIR.glob("*.png")),
        "notes": "Model, preprocessing, calibrator, thresholds and costs were all fixed on train and validation "
                 f"(policy commit {POLICY_COMMIT}). Nothing was fitted or chosen on test rows. An untuned baseline "
                 "XGBoost (PR #100) was scored on the blind test earlier on Dec 1; it is not this model.",
        "report_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return record


def write_outputs(record: dict, policy: dict) -> None:
    RESULTS.write_text(json.dumps(record, indent=2))
    print("Saved", RESULTS)
    if any(json.loads(l).get("task") == REGISTRY_TASK for l in REGISTRY.read_text(encoding="utf-8").splitlines()
           if l.strip()):
        print("Registry already has the blind-test line; not appending another.")
        return
    line = {
        "timestamp_utc": record["scored_utc"], "model": "xgboost", "task": REGISTRY_TASK,
        "feature_set": policy["model"]["feature_set"], "n_features": policy["preprocessing"]["n_features"],
        "n_categorical": policy["preprocessing"]["n_categorical"], "split_id": record["split_id"],
        "split_sizes": {"test": record["test_rows"]}, "seed": 42, "git_commit": record["scored_at_commit"],
        "metrics": {"test": {k: v for k, v in record["metrics"].items() if k != "dollar_capture"}},
        "model_sha256": MODEL_SHA256, "policy_commit": POLICY_COMMIT,
        "library_versions": {"xgboost": xgb.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__},
        "notes": "Frozen model (#71) scored once on the blind test with the frozen policy; see results/blind_test_task14.json",
    }
    with REGISTRY.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    print("Appended one line to", REGISTRY)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--report-only", action="store_true", help="never score; rebuild the report from saved scores")
    a = ap.parse_args(argv)

    if sha256(MODEL) != MODEL_SHA256:
        raise SystemExit("STOP: model SHA256 does not match the freeze record (#71).")
    policy = load_policy()
    print(f"Model SHA256 OK. Frozen policy matches commit {POLICY_COMMIT} on GitHub.")

    if a.report_only:
        if not SCORES.exists():
            raise SystemExit(f"STOP: {SCORES} does not exist; --report-only never scores.")
        if RESULTS.exists() and subprocess.run(["git", "ls-files", "--error-unmatch", RESULTS.as_posix()],
                                               capture_output=True).returncode == 0:
            raise SystemExit(f"STOP: {RESULTS} is committed; it is never overwritten.")
    else:
        if SCORES.exists() or RESULTS.exists():
            raise SystemExit(f"REFUSING TO SCORE: the blind test was already scored ({SCORES} or {RESULTS} exists). "
                             "Use --report-only to rebuild the report from the saved scores.")
        score_once(policy)

    record = report(policy)
    write_outputs(record, policy)
    h = record["headline"]
    print("\nHEADLINE (blind test, frozen model, frozen policy)")
    print(f"  AUPRC {h['auprc']:.4f} | ROC-AUC {h['roc_auc']:.4f} | recall at 1% review {h['recall_at_1pct_review']:.1%}"
          f" | at 5% {h['recall_at_5pct_review']:.1%}")
    print(f"  1% budget, expected loss >= ${h['primary_policy_threshold']:.2f}: "
          f"{h['primary_policy_fraud_dollar_share']:.1%} of fraud dollars, realized review rate "
          f"{h['primary_policy_realized_review_rate']:.2%}, net savings ${h['primary_policy_net_savings']:,.0f}")


if __name__ == "__main__":
    main()
