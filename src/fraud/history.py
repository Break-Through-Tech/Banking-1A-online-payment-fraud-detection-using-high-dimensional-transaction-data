"""Past-only transaction features for the behavioral proxy in issue #52."""

import numpy as np
import pandas as pd

from fraud.split import SECONDS_PER_DAY, TIME_COL

HISTORY_SET = "fe_v2_history"
HISTORY_INPUTS = (TIME_COL, "card1", "addr1", "D1", "TransactionAmt")
WINDOW_SECONDS = {"1h": 3600, "24h": SECONDS_PER_DAY, "7d": 7 * SECONDS_PER_DAY}


def transaction_history(transactions: pd.DataFrame) -> pd.DataFrame:
    """Return aligned features using windows [timestamp - width, timestamp).

    Missing proxy components suppress all history. Known proxies with no prior
    events have zero counts and sums. Missing amounts still count as events
    but are excluded from the sums and running mean.
    """
    time, card, address, d1, amount = (
        transactions[column].to_numpy(dtype=np.float64, na_value=np.nan)
        for column in HISTORY_INPUTS
    )
    anchor = np.floor(time / SECONDS_PER_DAY - d1)
    eligible = np.isfinite(time) & np.isfinite(card) & np.isfinite(address) & np.isfinite(anchor)
    rows = np.flatnonzero(eligible)
    order = np.lexsort((time[rows], anchor[rows], address[rows], card[rows]))
    rows = rows[order]

    features = {
        f"history_{stat}_{window}": np.full(len(time), np.nan, dtype=np.float32)
        for window in WINDOW_SECONDS
        for stat in ("count", "amount_sum")
    }
    recency = features["history_seconds_since_previous"] = np.full(len(time), np.nan)
    ratio = features["history_amount_to_mean"] = np.full(len(time), np.nan)
    for window in WINDOW_SECONDS:
        features[f"history_count_{window}"][rows] = 0
        features[f"history_amount_sum_{window}"][rows] = 0

    # Sort once, then use binary searches and prefix sums within repeat groups.
    boundaries = np.flatnonzero(
        (card[rows[1:]] != card[rows[:-1]])
        | (address[rows[1:]] != address[rows[:-1]])
        | (anchor[rows[1:]] != anchor[rows[:-1]])
    ) + 1
    boundaries = np.r_[0, boundaries, len(rows)]
    for group in np.flatnonzero(np.diff(boundaries) > 1):
        positions = rows[boundaries[group]:boundaries[group + 1]]
        timestamps, amounts = time[positions], amount[positions]
        known_amount = np.isfinite(amounts)
        totals = np.r_[0.0, np.cumsum(np.where(known_amount, amounts, 0.0))]
        counts = np.r_[0, np.cumsum(known_amount)]

        # Every transaction in a timestamp batch uses the same exclusive end.
        end = np.searchsorted(timestamps, timestamps, side="left")
        for window, seconds in WINDOW_SECONDS.items():
            start = np.searchsorted(timestamps, timestamps - seconds, side="left")
            features[f"history_count_{window}"][positions] = end - start
            features[f"history_amount_sum_{window}"][positions] = totals[end] - totals[start]

        has_previous = end > 0
        recency[positions[has_previous]] = timestamps[has_previous] - timestamps[end[has_previous] - 1]
        has_mean = known_amount & (counts[end] > 0) & (totals[end] != 0)
        ratio[positions[has_mean]] = amounts[has_mean] / (totals[end[has_mean]] / counts[end[has_mean]])

    return pd.DataFrame(features, index=transactions.index, dtype=np.float32)
