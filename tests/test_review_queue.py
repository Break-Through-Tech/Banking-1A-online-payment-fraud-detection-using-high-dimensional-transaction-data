from copy import deepcopy

import pytest

from fraud.review_queue import prioritize


def test_rankings_change_queue_membership_and_preserve_ties_and_model_flags():
    rows = [
        {"TransactionID": "A", "fraud_probability": .8, "expected_loss": 5, "flagged": False},
        {"TransactionID": "B", "fraud_probability": .5, "expected_loss": 15, "flagged": True},
        {"TransactionID": "C", "fraud_probability": .4, "expected_loss": 15, "flagged": False},
    ]
    original = deepcopy(rows)
    probability = prioritize(rows, "fraud_probability", 1)
    loss = prioritize(rows, "expected_loss", 1)
    assert [row["TransactionID"] for row in probability] == ["A", "B", "C"]
    assert [row["TransactionID"] for row in loss] == ["B", "C", "A"]
    assert [row["queue_rank"] for row in loss] == [1, 2, 3]
    assert [row["selected_for_queue"] for row in loss] == [True, False, False]
    assert [row["flagged"] for row in loss] == [True, False, False]
    assert rows == original


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -1, 1.1, True])
def test_incomplete_or_invalid_probability_cannot_create_a_partial_queue(value):
    with pytest.raises(ValueError, match="Every row"):
        prioritize([{"fraud_probability": value}], "fraud_probability", 1)
