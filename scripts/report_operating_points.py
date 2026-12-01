"""
Operating points of the frozen policy on the blind test (Nov Task 16, #74).

    python scripts/report_operating_points.py

Reads the saved blind-test scores (reports/blind_test/test_scores.parquet, written once by
scripts/score_blind_test.py) and the frozen policy (results/operating_policy_task16.json, commit
e60f98c). Nothing is scored again and no threshold is moved: each frozen threshold is applied as is
(flag when the ranking value >= threshold), using the same function as the scoring run.

Reports, for 1% and 5% review, ranked by expected loss and by fraud probability:
  - fraud caught (cases and dollars), precision, false positive rate, reviews per day, net savings,
  - the realized review rate, which drifts from the target because the thresholds were set on
    validation,
  - the same numbers week by week, to show the drift over the test month,
  - for comparison only, Mohit's alternative rule from docs/threshold_calibration.md: a fixed daily
    count (each day, review the top 1% or 5% of that day's transactions). This is a rule stated in
    advance, not a threshold chosen on test.

Writes results/operating_points_task16.json and docs/operating_points.md. Costs are the
placeholders from fraud.thresholds until advisor sign-off (#68).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from fraud import thresholds

OUT_JSON = Path("results/operating_points_task16.json")
OUT_DOC = Path("docs/operating_points.md")

_spec = importlib.util.spec_from_file_location("score_blind_test", Path(__file__).with_name("score_blind_test.py"))
sbt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sbt)


def load_saved_scores() -> pd.DataFrame:
    meta = json.loads(sbt.SCORES.with_suffix(".json").read_text())
    if meta["model_sha256"] != sbt.MODEL_SHA256 or meta["policy_commit"] != sbt.POLICY_COMMIT:
        raise SystemExit("STOP: saved scores do not come from the frozen model and policy.")
    scores = pd.read_parquet(sbt.SCORES)
    if len(scores) != sbt.TEST_ROWS:
        raise SystemExit("STOP: unexpected number of saved test scores.")
    return scores


def refuse_if_committed(path: Path) -> None:
    if path.exists() and subprocess.run(["git", "ls-files", "--error-unmatch", path.as_posix()],
                                        capture_output=True).returncode == 0:
        raise SystemExit(f"STOP: {path} is committed; results files are never overwritten.")


def ranking_value(pol: dict, p: np.ndarray, amount: np.ndarray) -> np.ndarray:
    if pol["serving_ranking"] == "expected_loss":
        return thresholds.expected_loss(p, amount, thresholds.CHARGEBACK_FEE)
    return p


def fixed_daily_count(y, p, amount, day, pol) -> dict:
    """Each day, review the top review_rate share of that day's transactions by the same ranking."""
    value = ranking_value(pol, p, amount)
    flagged = np.zeros(len(y), dtype=bool)
    for d in np.unique(day):
        idx = np.flatnonzero(day == d)
        k = max(1, int(np.ceil(pol["review_rate"] * len(idx))))
        flagged[idx[np.argsort(-value[idx], kind="stable")[:k]]] = True
    tp = int((flagged & (y == 1)).sum())
    k = int(flagged.sum())
    caught = float((amount * y)[flagged].sum())
    missed_cost = float(((amount + thresholds.CHARGEBACK_FEE) * y)[~flagged].sum())
    no_model = float(((amount + thresholds.CHARGEBACK_FEE) * y).sum())
    return {"flagged": k, "realized_review_rate": k / len(y), "reviews_per_day": k / len(np.unique(day)),
            "precision": tp / k, "recall": tp / max(int(y.sum()), 1),
            "fraud_dollar_share": caught / max(float((amount * y).sum()), 1e-9),
            "savings_vs_no_model": no_model - missed_cost - thresholds.REVIEW_COST * k}


def main():
    refuse_if_committed(OUT_JSON)
    policy = sbt.load_policy()
    s = load_saved_scores()
    y = s["isFraud"].to_numpy().astype(int)
    amount = s["TransactionAmt"].to_numpy(dtype=float)
    p = s["probability"].to_numpy()
    t = s["TransactionDT"].to_numpy()
    days = float((t.max() - t.min()) / 86_400)
    day = ((t - t.min()) // 86_400).astype(int)
    week = day // 7

    rows, weekly, daily = [], {}, {}
    for pol in policy["policies"]:
        key = f"{pol['strategy']}_{int(pol['review_rate'] * 100)}pct"
        test = sbt.apply_policy(y, p, amount, pol, days)
        rows.append({"policy": key, "threshold": pol["threshold"], "units": pol["threshold_units"],
                     "test": test, "validation": pol["validation"]})
        weekly[key] = []
        for w in np.unique(week):
            m = week == w
            wk = sbt.apply_policy(y[m], p[m], amount[m], pol, float(len(np.unique(day[m]))))
            weekly[key].append({"week": int(w) + 1, "days": int(len(np.unique(day[m]))), "rows": int(m.sum()),
                                "realized_review_rate": wk["realized_review_rate"],
                                "reviews_per_day": wk["reviews_per_day"], "precision": wk["precision"],
                                "recall": wk["recall"], "fraud_dollar_share": wk["fraud_dollar_share"]})
        daily[key] = fixed_daily_count(y, p, amount, day, pol)
        print(f"{key:<18} realized {test['realized_review_rate']:.2%} ({test['reviews_per_day']:.1f}/day) | "
              f"fraud $ {test['fraud_dollar_share']:.1%} | cases {test['recall']:.1%} | prec {test['precision']:.1%} | "
              f"net ${test['savings_vs_no_model']:,.0f} || fixed daily count: fraud $ {daily[key]['fraud_dollar_share']:.1%}, "
              f"net ${daily[key]['savings_vs_no_model']:,.0f}")

    record = {
        "task": "Nov Task 16 operating points of the frozen policy on the blind test (#74)",
        "policy_file": sbt.POLICY.as_posix(), "policy_commit": sbt.POLICY_COMMIT,
        "scores_file": sbt.SCORES.as_posix(), "test_rows": len(s), "test_days": round(days, 2),
        "test_frauds": int(y.sum()), "test_fraud_dollars": float((amount * y).sum()),
        "costs": policy["costs"], "frozen_thresholds": rows, "weekly": weekly,
        "fixed_daily_count_comparison": daily,
        "notes": "Thresholds frozen on validation (commit e60f98c) and applied unchanged. The fixed daily count is "
                 "Mohit's alternative rule from docs/threshold_calibration.md, shown for comparison; nothing was "
                 "chosen on test rows.",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    OUT_JSON.write_text(json.dumps(record, indent=2))
    write_doc(record)
    print("Saved", OUT_JSON, "and", OUT_DOC)


def pct(x):
    return f"{x:.1%}"


def write_doc(r: dict) -> None:
    label = {"expected_loss_1pct": "1%, expected loss", "expected_loss_5pct": "5%, expected loss",
             "score_1pct": "1%, fraud probability", "score_5pct": "5%, fraud probability"}
    unit = {"expected_loss": lambda v: f"${v:,.2f}", "score": lambda v: f"{v:.4f}"}
    L = ["# Operating Points of the Frozen Policy on the Blind Test (Nov Task 16, #74)", "",
         f"Model: frozen tuned XGBoost (#71) · Policy: `{r['policy_file']}`, frozen on validation in commit "
         f"`{r['policy_commit']}` before the blind test was scored · Blind test: {r['test_rows']:,} transactions over "
         f"{r['test_days']:.0f} days, {r['test_frauds']:,} frauds worth ${r['test_fraud_dollars']:,.0f}", "",
         "Each threshold below was set on validation and applied to the blind test **unchanged** (flag when the "
         "ranking value is at least the threshold). Costs are the placeholders from the business objective "
         "($20 chargeback fee per missed fraud, $5 per review) until advisor sign-off (#68).", "",
         "## Frozen thresholds: blind test vs validation", "",
         "| Budget and ranking | Threshold | Reviewed (test) | Reviews a day, test vs validation | Fraud dollars caught, test vs validation | Fraud cases caught, test vs validation | Precision, test vs validation | Net savings over 30 days, test vs validation |",
         "|---|---|---|---|---|---|---|---|"]
    for row in r["frozen_thresholds"]:
        te, va = row["test"], row["validation"]
        strat = row["policy"].rsplit("_", 1)[0]
        L.append(f"| {label[row['policy']]} | {unit[strat](row['threshold'])} | {te['realized_review_rate']:.2%} | "
                 f"{te['reviews_per_day']:.0f} vs {va['reviews_per_day']:.0f} | {pct(te['fraud_dollar_share'])} vs "
                 f"{pct(va['fraud_dollar_share'])} | {pct(te['recall'])} vs {pct(va['recall'])} | "
                 f"{pct(te['precision'])} vs {pct(va['precision'])} | ${te['savings_vs_no_model']:,.0f} vs "
                 f"${va['savings_vs_no_model']:,.0f} |")
    L += ["", "Legitimate customers flagged (false positive rate) on the blind test: " + "; ".join(
        f"{x['test']['fpr']:.2%} at {label[x['policy']]}" for x in r["frozen_thresholds"]) + ".", "",
          "## Drift over the test month (frozen thresholds, week by week)", "",
          "| Policy | Week | Days | Reviewed | Reviews a day | Fraud dollars caught | Fraud cases caught | Precision |",
          "|---|---|---|---|---|---|---|---|"]
    for key in ("expected_loss_1pct", "expected_loss_5pct"):
        for w in r["weekly"][key]:
            L.append(f"| {label[key]} | {w['week']} | {w['days']} | {w['realized_review_rate']:.2%} | "
                     f"{w['reviews_per_day']:.0f} | {pct(w['fraud_dollar_share'])} | {pct(w['recall'])} | "
                     f"{pct(w['precision'])} |")
    L += ["", "## For comparison: a fixed daily review count", "",
          "Mohit's threshold calibration recommends operating by daily review count rather than a frozen threshold "
          "(`docs/threshold_calibration.md`). The rule below was stated in advance (each day, review the top 1% or "
          "5% of that day's transactions by the same ranking), so it involves no choice made on test rows.", "",
          "| Budget and ranking | Frozen threshold: reviewed, fraud dollars, net savings | Fixed daily count: reviewed, fraud dollars, net savings |",
          "|---|---|---|"]
    for row in r["frozen_thresholds"]:
        te, dc = row["test"], r["fixed_daily_count_comparison"][row["policy"]]
        L.append(f"| {label[row['policy']]} | {te['realized_review_rate']:.2%}, {pct(te['fraud_dollar_share'])}, "
                 f"${te['savings_vs_no_model']:,.0f} | {dc['realized_review_rate']:.2%}, "
                 f"{pct(dc['fraud_dollar_share'])}, ${dc['savings_vs_no_model']:,.0f} |")
    L += ["", "The two rules do not review the same number of transactions: where the frozen threshold reviewed "
          "more than planned, part of its extra catch comes from the extra reviews. The fixed daily count keeps "
          "analyst workload on budget; the frozen threshold lets it drift with the scores.", "",
          "## Caveats", "",
          "- Costs are placeholders until #68. Different costs change the dollar figures, not the ranking.",
          "- A frozen threshold reviews more or fewer transactions than planned when scores drift; the realized "
          "review rate above is the honest measure of analyst workload.",
          "- One blind month. Week-level numbers rest on a few hundred frauds each, so small week-to-week moves "
          "are noise.", "",
          "## Files", "",
          "- `scripts/report_operating_points.py` (reads the saved scores; never scores)",
          "- `results/operating_points_task16.json`", ""]
    OUT_DOC.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
