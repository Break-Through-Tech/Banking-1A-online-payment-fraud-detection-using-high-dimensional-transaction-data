from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "reports" / "blind_test_predictions.csv"
OUTPUT_DIR = ROOT / "results" / "task19"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def recall_at_5_percent(y_true, scores):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    if y_true.sum() == 0:
        return np.nan

    number_to_review = max(1, int(np.ceil(len(y_true) * 0.05)))

    top_indices = np.argsort(scores)[::-1][:number_to_review]

    caught = y_true[top_indices].sum()

    return caught / y_true.sum()


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {INPUT}\n"
            "We still need to generate blind-test predictions."
        )

    df = pd.read_csv(INPUT)

    required_columns = [
        "isFraud",
        "prediction",
        "ProductCD",
        "card4",
        "card6",
        "DeviceType",
        "has_identity",
        "TransactionAmt",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    overall_auprc = average_precision_score(
        df["isFraud"],
        df["prediction"],
    )

    overall_recall = recall_at_5_percent(
        df["isFraud"],
        df["prediction"],
    )

    df["amount_band"] = pd.cut(
        df["TransactionAmt"],
        bins=[-np.inf, 25, 100, 250, 500, np.inf],
        labels=["<=25", "25-100", "100-250", "250-500", ">500"],
    )

    segment_columns = [
        "ProductCD",
        "card4",
        "card6",
        "DeviceType",
        "has_identity",
        "amount_band",
    ]

    results = []

    for column in segment_columns:
        for value, group in df.groupby(
            column,
            dropna=False,
            observed=True,
        ):
            y = group["isFraud"]
            scores = group["prediction"]

            fraud_count = int(y.sum())

            if fraud_count == 0:
                auprc = np.nan
                recall = np.nan
            else:
                auprc = average_precision_score(y, scores)

                recall = recall_at_5_percent(
                    y,
                    scores,
                )

            gap = overall_recall - recall

            flag = (
                gap > 0.10
                if pd.notna(gap)
                else False
            )

            results.append({
                "segment": column,
                "segment_value": str(value),
                "transactions": len(group),
                "fraud_count": fraud_count,
                "fraud_rate": y.mean(),
                "AUPRC": auprc,
                "Recall_at_5_percent": recall,
                "overall_Recall_at_5_percent": overall_recall,
                "recall_gap": gap,
                "FLAG": flag,
            })

    result_df = pd.DataFrame(results)

    result_df = result_df.sort_values(
        ["segment", "recall_gap"],
        ascending=[True, False],
    )

    csv_file = OUTPUT_DIR / "segment_metrics.csv"

    result_df.to_csv(csv_file, index=False)

    report_file = OUTPUT_DIR / "segment_robustness_report.md"

    with open(report_file, "w") as report:
        report.write("# Task 19: Robustness by Segment\n\n")

        report.write("## Overall Blind Test\n\n")

        report.write(
            f"- Overall AUPRC: **{overall_auprc:.4f}**\n"
        )

        report.write(
            f"- Overall Recall@5%: **{overall_recall:.4f}**\n\n"
        )

        report.write(
            "Segments are flagged when their Recall@5% is "
            "more than 10 percentage points below overall "
            "blind-test Recall@5%.\n\n"
        )

        report.write("## Segment Results\n\n")

        report.write(result_df.to_markdown(index=False))

        report.write("\n\n## Flagged Segments\n\n")

        flagged = result_df[result_df["FLAG"]]

        if flagged.empty:
            report.write("No segments were flagged.\n")
        else:
            report.write(flagged.to_markdown(index=False))

    print("\nTask #19 analysis complete!")
    print(f"\nOverall AUPRC: {overall_auprc:.4f}")
    print(f"Overall Recall@5%: {overall_recall:.4f}")
    print(f"\nCSV saved to: {csv_file}")
    print(f"Report saved to: {report_file}")

    print("\nFlagged segments:")
    print(result_df[result_df["FLAG"]].to_string(index=False))


if __name__ == "__main__":
    main()
