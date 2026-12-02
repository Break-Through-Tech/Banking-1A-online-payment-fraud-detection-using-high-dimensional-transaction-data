"""Capacity-based triage for a single batch of already-scored transactions."""

from __future__ import annotations

import math


def prioritize(rows: list[dict], ranking: str, capacity: int) -> list[dict]:
    """Rank a complete queue, breaking ties by input order.

    The ranking field is either calibrated probability or expected loss.
    Missing values fail the whole queue, so its capacity is applied to a
    known cohort. Existing model flags are carried through unchanged.
    """
    if ranking not in {"fraud_probability", "expected_loss"}:
        raise ValueError("Select calibrated probability or expected loss.")
    if type(capacity) is not int or not 0 <= capacity <= len(rows):
        raise ValueError("Review capacity must be between zero and the batch size.")

    for row in rows:
        value = row.get(ranking)
        upper = 1 if ranking == "fraud_probability" else math.inf
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= upper):
            raise ValueError("Every row needs a valid value for the selected ranking.")

    ordered = sorted(rows, key=lambda row: row[ranking], reverse=True)
    return [
        {**row, "queue_rank": rank, "selected_for_queue": rank <= capacity}
        for rank, row in enumerate(ordered, start=1)
    ]
