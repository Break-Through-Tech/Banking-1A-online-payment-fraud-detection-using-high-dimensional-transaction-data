"""Analyze saved predictions or reproduce supported October archive summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from fraud.error_analysis import AMOUNT_BANDS, analyze_errors
from fraud.split import ID_COL

BLUE = "#235E83"
AMBER = "#A45328"
OCTOBER = "October tuned XGBoost · validation days 122–151"


def _save(fig, output, name, title, source):
    fig.suptitle(title, fontsize=14, fontweight="bold", x=.02, ha="left")
    fig.text(.02, .865, source, va="top", fontsize=9, color="#425669")
    fig.tight_layout(rect=(0, 0, 1, .815))
    fig.savefig(output / name, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _bars(values, labels, output, name, title, source, *, percent=False):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    bars = ax.barh(labels, values, color=[BLUE, AMBER])
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{v:.1%}" if percent else '$' + f"{v:,.0f}" for v in values], padding=5)
    ax.set_xlim(0, 1.17 if percent else max(values) * 1.22 or 1)
    if percent:
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=.22)
    ax.set_axisbelow(True)
    _save(fig, output, name, title, source)


def _segment_chart(metrics, segment, output, source, min_support):
    data = metrics.loc[metrics["segment"] == segment].copy()
    if data.empty:
        return
    if segment in ("amount_band", "hour"):
        order = {str(key): n for n, key in enumerate(AMOUNT_BANDS if segment == "amount_band" else range(24))}
        data["order"] = data["group"].map(order)
        data = data.sort_values("order")
    if segment == "has_identity":
        data["group"] = data["group"].replace({"True": "Record present", "False": "No record"})
    fig, axes = plt.subplots(1, 2, figsize=(11, max(3.5, .29 * len(data) + 1.8)), sharey=True)
    positions = np.arange(len(data))
    for ax, rate, denominator, color, label in (
        (axes[0], "miss_rate", "fraud", BLUE, "Miss rate among frauds"),
        (axes[1], "false_positive_rate", "legitimate", AMBER, "False positive rate among legitimate transactions"),
    ):
        values = data[rate].to_numpy(dtype=float, na_value=np.nan)
        shown = np.isfinite(values)
        ax.barh(positions[shown], values[shown], color=color, height=.58)
        for y, value, count in zip(positions, values, data[denominator], strict=True):
            label_text = f"{value:.1%} (n={count:,})" if np.isfinite(value) else f"n={count:,} · below minimum"
            ax.text(0 if not np.isfinite(value) else value, y, "  " + label_text, va="center", fontsize=8)
        ax.set_xlim(0, max(values[shown], default=0) * 1.3 + .035)
        ax.set_title(label, fontsize=10, loc="left")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
    axes[0].set_yticks(positions, data["group"].tolist())
    axes[0].invert_yaxis()
    _save(fig, output, f"errors_by_{segment.lower()}.png", f"Validation error rates by {segment}",
          f"{source} | Minimum denominator {min_support}")


def write_analysis(result, output, source, min_support):
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("false_negative_summary", result.false_negatives), ("false_positive_summary", result.false_positives),
        ("segment_errors", result.segments), ("caught_vs_missed_profile", result.fraud_profile),
    ):
        table.to_csv(output / f"{name}.csv", index=False)
    if not result.highest_missed.empty:
        result.highest_missed.to_csv(output / "highest_value_missed.csv", index=False)
    summary = result.false_negatives.iloc[0]
    _bars([summary["fraud_dollars_caught"], summary["fraud_dollars_missed"]], ["Caught", "Missed"],
          output, "fraud_dollars_caught_vs_missed.png", "Fraud dollars caught and missed", source)
    for segment in result.segments["segment"].unique():
        _segment_chart(result.segments, segment, output, source, min_support)
    profile = result.fraud_profile
    if "identity_unavailable_share" in profile and profile["identity_unavailable_share"].notna().all():
        _bars(profile["identity_unavailable_share"].tolist(), profile["outcome"].tolist(), output,
              "identity_caught_vs_missed.png", "Frauds without an identity record",
              f"{source} | Among known identity status", percent=True)


def write_october_archive(archive, output):
    """Reproduce archived aggregates without reconstructing row-level decisions."""
    fraud = pd.read_csv(archive / "missed_vs_caught.csv")
    caught, missed = fraud.iloc[0], fraud.iloc[1]
    total = fraud["count"].sum()
    amount = fraud["total_amount"].sum()
    ops = pd.read_csv(archive / "operating_points.csv")
    op = ops.loc[ops["strategy"].eq("score") & ops["review_rate"].eq(.05)].iloc[0]
    archive_sizes = json.loads((archive / "summary.json").read_text(encoding="utf-8"))
    legitimate = archive_sizes["rows"] - archive_sizes["frauds"]
    fp = int(op["flagged"] - op["fraud_caught"])
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "caught_fraud": int(caught["count"]), "missed_fraud": int(missed["count"]),
        "fraud": total, "miss_rate": missed["count"] / total,
        "fraud_dollars_caught": caught["total_amount"], "fraud_dollars_missed": missed["total_amount"],
        "fraud_dollar_share_missed": missed["total_amount"] / amount, "source": "missed_vs_caught.csv",
    }]).to_csv(output / "false_negative_summary.csv", index=False)
    pd.DataFrame([{
        "legitimate": legitimate, "legitimate_flagged": fp, "false_positive_rate": fp / legitimate,
        "legitimate_value_flagged": None, "source": "operating_points.csv (score, 5% review); summary.json",
    }]).to_csv(output / "false_positive_summary.csv", index=False)
    profile = fraud.assign(identity_unavailable_share=1 - fraud["has_identity_share"],
                           source="missed_vs_caught.csv")
    profile.to_csv(output / "caught_vs_missed_profile.csv", index=False)
    source = f"{OCTOBER} | Top 5% by score · missed_vs_caught.csv"
    _bars(fraud["total_amount"].tolist(), ["Caught", "Missed"], output,
          "fraud_dollars_caught_vs_missed.png", "Fraud dollars caught and missed", source)
    _bars(profile["identity_unavailable_share"].tolist(), ["Caught", "Missed"], output,
          "identity_caught_vs_missed.png", "Frauds without an identity record", source, percent=True)


def _read(path):
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
        if ID_COL in frame:
            frame[ID_COL] = frame[ID_COL].astype("string")
        return frame
    return pd.read_csv(path, dtype={ID_COL: "string"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transactions", type=Path, help="CSV or Parquet with IDs, amounts and isFraud")
    parser.add_argument("--predictions", type=Path, help="CSV or Parquet with IDs and scores")
    decision = parser.add_mutually_exclusive_group()
    decision.add_argument("--threshold", type=float, help="Flag scores greater than or equal to this cutoff")
    decision.add_argument("--decisions", type=Path, help="CSV or Parquet with IDs and saved flags")
    parser.add_argument("--score-col", default="fraud_score")
    parser.add_argument("--flag-col", default="flagged")
    parser.add_argument("--period", help="Model and evaluation cohort label for the figure subtitles")
    parser.add_argument("--validation-ids", type=Path, help="Optional validation-only ID allowlist")
    parser.add_argument("--min-support", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=10, help="Use 0 to omit the row-level detail export")
    parser.add_argument("--october-archive", type=Path, help="Use October aggregate results in place of row data")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.october_archive:
        if any(value is not None for value in (
            args.transactions, args.predictions, args.decisions, args.threshold, args.period, args.validation_ids,
        )):
            parser.error("Use either --october-archive or row-level inputs")
        write_october_archive(args.october_archive, args.out)
        return
    if not (args.transactions and args.predictions and args.period) or (args.threshold is None and args.decisions is None):
        parser.error("Provide transactions, predictions, period, and one of threshold or decisions")

    transactions = _read(args.transactions)
    if args.validation_ids:
        allowlist = _read(args.validation_ids)[ID_COL]
        if ID_COL not in transactions or not transactions[ID_COL].isin(allowlist.dropna()).all():
            parser.error("Transaction cohort contains IDs outside the supplied validation allowlist")
    result = analyze_errors(
        transactions, _read(args.predictions), threshold=args.threshold,
        decisions=_read(args.decisions) if args.decisions else None, score_col=args.score_col,
        flag_col=args.flag_col, min_support=args.min_support, top_n=args.top_n,
    )
    rule = f"Score ≥ {args.threshold:g}" if args.threshold is not None else "Recorded flag decisions"
    write_analysis(result, args.out, f"{args.period} | {rule}", args.min_support)
    metadata = {
        "period": args.period, "threshold": args.threshold,
        "transactions": str(args.transactions), "predictions": str(args.predictions),
        "decisions": str(args.decisions) if args.decisions else None,
        "validation_ids": str(args.validation_ids) if args.validation_ids else None,
        "score_column": args.score_col, "flag_column": args.flag_col, "minimum_support": args.min_support,
    }
    (args.out / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
