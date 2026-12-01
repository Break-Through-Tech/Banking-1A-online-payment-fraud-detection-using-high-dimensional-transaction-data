"""
Robustness of the frozen model by segment on the blind test (Nov Task 19, #76), plus where the
primary policy misses fraud (Nov Task 18, #50).

    python scripts/robustness_by_segment_task19.py

Reads the saved blind-test scores (reports/blind_test/test_scores.parquet, written once by
scripts/score_blind_test.py) and the frozen policy (commit e60f98c). Nothing is scored again. To
label segments it reads only these descriptive columns for the blind-test IDs: ProductCD, card4,
card6, DeviceType, has_identity (amount comes with the saved scores).

For every segment of ProductCD, card4, card6, DeviceType, has_identity and amount band
(< $25, $25-100, $100-250, $250-500, $500+), it reports size, frauds, fraud rate, AUPRC, and recall
under the frozen 5% thresholds applied to all transactions (fraud probability, the primary measure,
and expected loss). A segment is flagged when its recall at the frozen 5% probability threshold is
more than 10 points below the overall recall. Segments with fewer than 30 frauds are marked too
small to judge.

Missed fraud (#50): under the primary policy (1% budget, expected loss >= the frozen threshold),
the frauds and fraud dollars missed in each segment.

Writes results/robustness_task19.json and docs/robustness_by_segment.md.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud import thresholds
from fraud.config import PARQUET_PATH

OUT_JSON = Path("results/robustness_task19.json")
OUT_DOC = Path("docs/robustness_by_segment.md")
SEGMENT_COLS = ["ProductCD", "card4", "card6", "DeviceType", "has_identity"]
AMOUNT_BANDS = [(0, 25, "under $25"), (25, 100, "$25 to $100"), (100, 250, "$100 to $250"),
                (250, 500, "$250 to $500"), (500, np.inf, "$500 and up")]
MIN_FRAUDS = 30
FLAG_GAP = 0.10

_spec = importlib.util.spec_from_file_location("score_blind_test", Path(__file__).with_name("score_blind_test.py"))
sbt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sbt)


def refuse_if_committed(path: Path) -> None:
    if path.exists() and subprocess.run(["git", "ls-files", "--error-unmatch", path.as_posix()],
                                        capture_output=True).returncode == 0:
        raise SystemExit(f"STOP: {path} is committed; results files are never overwritten.")


def flags_for(pol: dict, p: np.ndarray, amount: np.ndarray) -> np.ndarray:
    value = (thresholds.expected_loss(p, amount, thresholds.CHARGEBACK_FEE)
             if pol["serving_ranking"] == "expected_loss" else p)
    return value >= pol["threshold"]


def main():
    refuse_if_committed(OUT_JSON)
    policy = sbt.load_policy()
    meta = json.loads(sbt.SCORES.with_suffix(".json").read_text())
    if meta["model_sha256"] != sbt.MODEL_SHA256 or meta["policy_commit"] != sbt.POLICY_COMMIT:
        raise SystemExit("STOP: saved scores do not come from the frozen model and policy.")
    s = pd.read_parquet(sbt.SCORES)
    seg = pd.read_parquet(PARQUET_PATH, engine="pyarrow", columns=["TransactionID", *SEGMENT_COLS],
                          filters=[("TransactionID", "in", s["TransactionID"].tolist())])
    if len(seg) != len(s) or len(s) != sbt.TEST_ROWS:
        raise SystemExit("STOP: segment columns do not line up with the saved scores.")
    df = s.merge(seg, on="TransactionID", how="left", validate="one_to_one")

    y = df["isFraud"].to_numpy().astype(int)
    amount = df["TransactionAmt"].to_numpy(dtype=float)
    p = df["probability"].to_numpy()
    pols = {f"{x['strategy']}_{int(x['review_rate'] * 100)}pct": x for x in policy["policies"]}
    flag_prob5 = flags_for(pols["score_5pct"], p, amount)
    flag_el5 = flags_for(pols["expected_loss_5pct"], p, amount)
    flag_el1 = flags_for(pols["expected_loss_1pct"], p, amount)

    band = pd.Series("", index=df.index)
    for lo, hi, name in AMOUNT_BANDS:
        band[(df["TransactionAmt"] >= lo) & (df["TransactionAmt"] < hi)] = name
    df["amount_band"] = band
    for c in SEGMENT_COLS:
        df[c] = df[c].astype("string").fillna("missing")

    overall = {"rows": len(df), "frauds": int(y.sum()), "fraud_rate": float(y.mean()),
               "auprc": float(average_precision_score(y, p)),
               "recall_prob5": float(flag_prob5[y == 1].mean()), "recall_el5": float(flag_el5[y == 1].mean()),
               "missed_frauds_el1": int(((~flag_el1) & (y == 1)).sum()),
               "missed_fraud_dollars_el1": float((amount * y)[~flag_el1].sum())}

    segments = []
    for col in [*SEGMENT_COLS, "amount_band"]:
        order = [b[2] for b in AMOUNT_BANDS] if col == "amount_band" else df[col].value_counts().index.tolist()
        for val in order:
            m = (df[col] == val).to_numpy()
            if not m.any():
                continue
            ym, frauds = y[m], int(y[m].sum())
            missed = (~flag_el1[m]) & (ym == 1)
            row = {"segment": col, "value": str(val), "rows": int(m.sum()), "frauds": frauds,
                   "fraud_rate": float(ym.mean()), "fraud_dollars": float((amount[m] * ym).sum()),
                   "auprc": float(average_precision_score(ym, p[m])) if 0 < frauds < m.sum() else None,
                   "recall_prob5": float(flag_prob5[m][ym == 1].mean()) if frauds else None,
                   "recall_el5": float(flag_el5[m][ym == 1].mean()) if frauds else None,
                   "too_small": frauds < MIN_FRAUDS,
                   "missed_frauds_el1": int(missed.sum()),
                   "missed_fraud_dollars_el1": float((amount[m] * ym)[~flag_el1[m]].sum())}
            row["flag_low_recall"] = (not row["too_small"] and row["recall_prob5"] is not None
                                      and row["recall_prob5"] < overall["recall_prob5"] - FLAG_GAP)
            segments.append(row)

    flagged = [r for r in segments if r["flag_low_recall"]]
    # How much the flagged segments overlap (they may be the same transactions seen three ways).
    masks = {f"{r['segment']}={r['value']}": (df[r["segment"]] == r["value"]).to_numpy() for r in flagged}
    overlap = {}
    if len(masks) > 1:
        union = np.logical_or.reduce(list(masks.values()))
        inter = np.logical_and.reduce(list(masks.values()))
        overlap = {"rows_in_any_flagged": int(union.sum()), "rows_in_all_flagged": int(inter.sum()),
                   "share_of_union_in_all": float(inter.sum() / max(union.sum(), 1)),
                   "frauds_in_any_flagged": int((union & (y == 1)).sum()),
                   "frauds_in_all_flagged": int((inter & (y == 1)).sum()),
                   "recall_prob5_in_all_flagged": float(flag_prob5[inter & (y == 1)].mean()) if (inter & (y == 1)).any() else None}
    print(f"overall: AUPRC {overall['auprc']:.4f}, recall at frozen 5% probability threshold {overall['recall_prob5']:.1%}")
    for r in segments:
        mark = "FLAG" if r["flag_low_recall"] else ("small" if r["too_small"] else "")
        rec = "n/a" if r["recall_prob5"] is None else f"{r['recall_prob5']:.1%}"
        au = "n/a" if r["auprc"] is None else f"{r['auprc']:.3f}"
        print(f"  {r['segment']:<12} {r['value']:<18} rows {r['rows']:>6,} frauds {r['frauds']:>5,} "
              f"AUPRC {au:>6} recall5 {rec:>6} {mark}")

    record = {"task": "Nov Task 19 robustness by segment on the blind test (#76), with missed fraud (#50)",
              "policy_commit": sbt.POLICY_COMMIT, "scores_file": sbt.SCORES.as_posix(),
              "recall_measure": "recall at the frozen 5% fraud-probability threshold, applied to all transactions",
              "flag_rule": f"recall more than {FLAG_GAP:.0%} points below overall, segments with >= {MIN_FRAUDS} frauds",
              "missed_fraud_policy": "1% budget, expected loss >= frozen threshold (primary policy)",
              "overall": overall, "segments": segments,
              "flagged": [f"{r['segment']}={r['value']}" for r in flagged], "flagged_overlap": overlap,
              "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    OUT_JSON.write_text(json.dumps(record, indent=2))
    write_doc(record)
    print("Saved", OUT_JSON, "and", OUT_DOC)


def write_doc(r: dict) -> None:
    o = r["overall"]
    names = {"ProductCD": "Product code", "card4": "Card network", "card6": "Card type",
             "DeviceType": "Device type", "has_identity": "Has identity record", "amount_band": "Amount band"}
    L = ["# Robustness by Segment on the Blind Test (Nov Task 19, #76)", "",
         f"Model: frozen tuned XGBoost (#71), scored once on the blind test (#72) · Policy frozen on validation in "
         f"commit `{r['policy_commit']}` · {o['rows']:,} transactions, {o['frauds']:,} frauds ({o['fraud_rate']:.2%})", "",
         f"**Recall** here is the share of a segment's frauds flagged by the frozen **5% fraud-probability threshold**, "
         f"applied to all transactions (overall: **{o['recall_prob5']:.1%}**). The 5% expected-loss threshold is shown "
         f"too (overall {o['recall_el5']:.1%}); it favours large transactions by design. A segment is **flagged** when "
         f"its recall is more than 10 points below the overall rate. Segments with fewer than {MIN_FRAUDS} frauds are "
         f"marked too small to judge. Overall AUPRC: {o['auprc']:.3f}.", ""]
    if r["flagged"]:
        L += ["**Flagged segments:** " + ", ".join(f"`{x}`" for x in r["flagged"]) + ".", ""]
        ov = r.get("flagged_overlap") or {}
        if ov:
            text = (f"Overlap: {ov['share_of_union_in_all']:.0%} of the {ov['rows_in_any_flagged']:,} transactions in "
                    f"any flagged segment are in all of them ({ov['rows_in_all_flagged']:,} transactions, "
                    f"{ov['frauds_in_all_flagged']:,} frauds, recall {ov['recall_prob5_in_all_flagged']:.1%}).")
            if ov["share_of_union_in_all"] >= 0.7:
                text += (" So the flags largely describe **one group**, not separate problems: transactions in all "
                         "flagged segments at once, where the model has the least information to go on.")
            L += [text, ""]
    else:
        L += ["**No segment is flagged.**", ""]
    for col in [*SEGMENT_COLS, "amount_band"]:
        L += [f"## {names[col]}", "",
              "| Segment | Transactions | Frauds | Fraud rate | AUPRC | Recall, 5% probability | Recall, 5% expected loss | Note |",
              "|---|---|---|---|---|---|---|---|"]
        for s in [x for x in r["segments"] if x["segment"] == col]:
            note = "**flagged**" if s["flag_low_recall"] else ("too small to judge" if s["too_small"] else "")
            f = lambda v, d="{:.1%}": "n/a" if v is None else d.format(v)  # noqa: E731
            L.append(f"| {s['value']} | {s['rows']:,} | {s['frauds']:,} | {s['fraud_rate']:.2%} | "
                     f"{f(s['auprc'], '{:.3f}')} | {f(s['recall_prob5'])} | {f(s['recall_el5'])} | {note} |")
        L.append("")
    L += ["## Where the primary policy misses fraud (Task 18, #50)", "",
          f"Primary policy: 1% budget, expected loss at or above the frozen threshold. It misses "
          f"{o['missed_frauds_el1']:,} of {o['frauds']:,} frauds, worth ${o['missed_fraud_dollars_el1']:,.0f}.", "",
          "| Segment | Missed frauds | Share of missed frauds | Missed fraud dollars | Share of missed dollars |",
          "|---|---|---|---|---|"]
    for col in ("ProductCD", "has_identity", "amount_band"):
        for s in [x for x in r["segments"] if x["segment"] == col]:
            L.append(f"| {names[col]}: {s['value']} | {s['missed_frauds_el1']:,} | "
                     f"{s['missed_frauds_el1'] / max(o['missed_frauds_el1'], 1):.1%} | "
                     f"${s['missed_fraud_dollars_el1']:,.0f} | "
                     f"{s['missed_fraud_dollars_el1'] / max(o['missed_fraud_dollars_el1'], 1e-9):.1%} |")
    L += ["", "## Caveats", "",
          "- One blind month. Small segments carry wide uncertainty even above the 30-fraud cut-off.",
          "- Segments overlap (a transaction is in one segment of each table), so the tables are not independent.",
          "- The expected-loss policy deliberately trades small frauds for large ones, so low recall on small "
          "amounts under that policy is expected, not a defect.", "",
          "## Files", "",
          "- `scripts/robustness_by_segment_task19.py` (reads the saved scores; never scores)",
          "- `results/robustness_task19.json`", ""]
    OUT_DOC.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
