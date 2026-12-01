"""Diagnose errors at an explicit operating point on aligned transactions."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from fraud.split import ID_COL, TIME_COL

LABEL = "isFraud"
AMOUNT = "TransactionAmt"
SEGMENTS = ("ProductCD", "card4", "card6", "DeviceType", "has_identity", "hour", "amount_band")
AMOUNT_EDGES = [0, 25, 100, 250, 500, np.inf]
AMOUNT_BANDS = ["0–<25", "25–<100", "100–<250", "250–<500", "500+"]


@dataclass
class ErrorAnalysis:
    false_negatives: pd.DataFrame
    false_positives: pd.DataFrame
    segments: pd.DataFrame
    fraud_profile: pd.DataFrame
    highest_missed: pd.DataFrame


def _indexed(frame: pd.DataFrame, name: str, columns: list[str]) -> pd.DataFrame:
    if not frame.columns.is_unique:
        raise ValueError(f"{name} has duplicate columns")
    missing = {ID_COL, *columns} - set(frame)
    if missing:
        raise ValueError(f"{name} missing required columns: {', '.join(sorted(missing))}")
    ids = frame[ID_COL]
    if ids.isna().any() or ids.astype("string").str.strip().eq("").any():
        raise ValueError(f"{name} has missing {ID_COL} values")
    if ids.duplicated().any():
        raise ValueError(f"{name} has duplicate {ID_COL} values")
    return frame.set_index(ID_COL)


def _align(frame, name, columns, ids):
    indexed = _indexed(frame, name, columns)
    if not ids.isin(indexed.index).all() or not indexed.index.isin(ids).all():
        raise ValueError(f"{name} {ID_COL} values do not match transactions")
    return indexed.loc[ids, columns]


def _number(series, name, *, allow_missing=False):
    numeric = pd.to_numeric(series, errors="coerce")
    if pd.api.types.is_complex_dtype(numeric) or pd.api.types.is_bool_dtype(numeric):
        raise ValueError(f"{name} must contain finite numeric values")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(values)
    if allow_missing:
        valid |= series.isna().to_numpy()
    if not valid.all():
        raise ValueError(f"{name} must contain finite numeric values")
    return pd.Series(values, index=series.index)


def _binary(series, name, *, allow_missing=False):
    valid = series.isin([0, 1])
    if allow_missing:
        valid |= series.isna()
    if not valid.all():
        raise ValueError(f"{name} must contain only 0/1 or Boolean values")
    return series.astype("boolean")


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def _segment_metrics(data, min_support):
    columns = [
        "segment", "group", "is_missing", "transactions", "fraud", "legitimate",
        "caught_fraud", "false_negatives", "false_positives", "fraud_dollars_caught",
        "fraud_dollars_missed", "legitimate_value_flagged", "miss_rate", "false_positive_rate",
        "share_of_false_positives", "low_fraud_support", "low_legitimate_support",
    ]
    parts = []
    total_fp = data["false_positives"].sum()
    for segment in SEGMENTS:
        if segment not in data:
            continue
        group = data.groupby(segment, dropna=False, observed=True, sort=False)
        summary = group.agg(
            transactions=("fraud", "size"), fraud=("fraud", "sum"), legitimate=("legitimate", "sum"),
            caught_fraud=("caught_fraud", "sum"), false_negatives=("false_negatives", "sum"),
            false_positives=("false_positives", "sum"), fraud_dollars_caught=("fraud_dollars_caught", "sum"),
            fraud_dollars_missed=("fraud_dollars_missed", "sum"),
            legitimate_value_flagged=("legitimate_value_flagged", "sum"),
        ).reset_index()
        values = summary.pop(segment).astype("string")
        summary["segment"] = segment
        summary["is_missing"] = values.isna()
        summary["group"] = values.fillna("(missing)")
        summary["low_fraud_support"] = summary["fraud"] < min_support
        summary["low_legitimate_support"] = summary["legitimate"] < min_support
        summary["miss_rate"] = summary["false_negatives"] / summary["fraud"].where(~summary["low_fraud_support"])
        summary["false_positive_rate"] = summary["false_positives"] / summary["legitimate"].where(
            ~summary["low_legitimate_support"]
        )
        summary["share_of_false_positives"] = summary["false_positives"] / total_fp if total_fp else np.nan
        parts.append(summary[columns])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def _fraud_profile(data):
    summaries = []
    for name, mask in (("Caught", data["caught_fraud"]), ("Missed", data["false_negatives"])):
        cohort = data.loc[mask]
        row = {"outcome": name, "count": len(cohort), "total_amount": cohort[AMOUNT].sum(),
               "median_amount": cohort[AMOUNT].median() if len(cohort) else np.nan}
        if "ProductCD" in cohort:
            product = cohort["ProductCD"]
            row["product_known"] = int(product.notna().sum())
            row["product_w"] = int(product.eq("W").sum())
            row["product_w_share"] = _ratio(row["product_w"], row["product_known"])
        if "has_identity" in cohort:
            identity = cohort["has_identity"]
            row["identity_known"] = int(identity.notna().sum())
            row["identity_unavailable"] = int(identity.eq(False).sum())
            row["identity_unavailable_share"] = _ratio(row["identity_unavailable"], row["identity_known"])
        summaries.append(row)
    return pd.DataFrame(summaries)


def analyze_errors(
    transactions: pd.DataFrame, predictions: pd.DataFrame, *,
    threshold: float | None = None, decisions: pd.DataFrame | None = None,
    score_col: str = "fraud_score", flag_col: str = "flagged", min_support: int = 20, top_n: int = 10,
) -> ErrorAnalysis:
    """Analyze a cohort using a score cutoff or ID-keyed saved review decisions."""
    if (threshold is None) == (decisions is None):
        raise ValueError("Supply exactly one of threshold or decisions")
    if type(min_support) is not int or min_support < 1 or type(top_n) is not int or top_n < 0:
        raise ValueError("min_support must be a positive integer and top_n a nonnegative integer")

    data = _indexed(transactions, "transactions", [LABEL, AMOUNT]).copy()
    if data.empty:
        raise ValueError("transactions must contain at least one row")
    scores = _number(_align(predictions, "predictions", [score_col], data.index)[score_col], score_col)
    data[LABEL] = _binary(data[LABEL], LABEL).astype(bool)
    data[AMOUNT] = _number(data[AMOUNT], AMOUNT)
    if data[AMOUNT].lt(0).any():
        raise ValueError(f"{AMOUNT} must be nonnegative")
    if decisions is not None:
        flags = _align(decisions, "decisions", [flag_col], data.index)[flag_col]
        flagged = _binary(flags, flag_col).astype(bool)
    else:
        if not isinstance(threshold, Real) or isinstance(threshold, (bool, np.bool_)) or not np.isfinite(threshold):
            raise ValueError("threshold must be a finite number")
        flagged = scores >= threshold

    if "has_identity" in data:
        data["has_identity"] = _binary(data["has_identity"], "has_identity", allow_missing=True)
    if TIME_COL in data:
        time = _number(data[TIME_COL], TIME_COL, allow_missing=True)
        data["hour"] = (time // 3600 % 24).astype("Int64")
    data["amount_band"] = pd.cut(data[AMOUNT], AMOUNT_EDGES, labels=AMOUNT_BANDS, right=False)
    data["fraud"] = data[LABEL]
    data["legitimate"] = ~data[LABEL]
    data["caught_fraud"] = data["fraud"] & flagged
    data["false_negatives"] = data["fraud"] & ~flagged
    data["false_positives"] = data["legitimate"] & flagged
    for column, indicator in (("fraud_dollars_caught", "caught_fraud"), ("fraud_dollars_missed", "false_negatives"),
                              ("legitimate_value_flagged", "false_positives")):
        data[column] = data[AMOUNT].where(data[indicator], 0)

    fraud = int(data["fraud"].sum())
    legitimate = len(data) - fraud
    fn = int(data["false_negatives"].sum())
    fp = int(data["false_positives"].sum())
    caught_dollars = float(data["fraud_dollars_caught"].sum())
    missed_dollars = float(data["fraud_dollars_missed"].sum())
    negatives = pd.DataFrame([{
        "transactions": len(data), "fraud": fraud, "missed_fraud": fn, "caught_fraud": fraud - fn,
        "miss_rate": _ratio(fn, fraud), "fraud_dollars_caught": caught_dollars,
        "fraud_dollars_missed": missed_dollars, "fraud_dollar_share_missed": _ratio(missed_dollars, caught_dollars + missed_dollars),
    }])
    positives = pd.DataFrame([{
        "transactions": len(data), "legitimate": legitimate, "legitimate_flagged": fp,
        "false_positive_rate": _ratio(fp, legitimate), "legitimate_value_flagged": data["legitimate_value_flagged"].sum(),
    }])
    detail_columns = [AMOUNT, *(col for col in SEGMENTS if col in data)]
    missed = data.loc[data["false_negatives"], detail_columns].copy()
    missed.insert(1, "prediction_score", scores.loc[missed.index])
    highest = missed.nlargest(top_n, AMOUNT, keep="first").reset_index()
    return ErrorAnalysis(negatives, positives, _segment_metrics(data, min_support), _fraud_profile(data), highest)
