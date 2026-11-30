import numpy as np
import pandas as pd
import pytest

from fraud.error_analysis import analyze_errors
from scripts import analyze_prediction_errors as cli


@pytest.fixture
def cohort():
    transactions = pd.DataFrame({
        "TransactionID": ["01", "02", "03", "04", "05", "06"],
        "isFraud": [1, 1, 1, 0, 0, 0],
        "TransactionAmt": [100, 50, 350, 20, 80, 0],
        "ProductCD": ["W", "C", "W", "W", None, "C"],
        "card4": ["visa", "visa", "mastercard", "visa", None, "visa"],
        "card6": ["debit", "credit", "debit", "debit", "credit", "credit"],
        "DeviceType": ["desktop", None, "mobile", None, None, "mobile"],
        "has_identity": [0, 1, None, 0, None, 1],
        "TransactionDT": [0, 3600, 90000, None, 0, 3600],
    })
    predictions = pd.DataFrame({
        "TransactionID": ["04", "06", "02", "01", "05", "03"],
        "fraud_score": [.9, .2, .5, .1, .8, .3],
    })
    return transactions, predictions


def test_threshold_counts_dollars_segments_and_alignment(cohort):
    result = analyze_errors(*cohort, threshold=.5, min_support=1)
    fn, fp = result.false_negatives.iloc[0], result.false_positives.iloc[0]
    assert fn["missed_fraud"] == 2 and fn["fraud"] == 3
    assert fn["fraud_dollars_caught"] == 50 and fn["fraud_dollars_missed"] == 450
    assert fn["fraud_dollar_share_missed"] == .9
    assert fp["legitimate_flagged"] == 2 and fp["legitimate"] == 3
    assert fp["false_positive_rate"] == pytest.approx(2 / 3)
    assert fp["legitimate_value_flagged"] == 100
    assert result.highest_missed["TransactionID"].tolist() == ["03", "01"]
    assert result.highest_missed["prediction_score"].tolist() == [.3, .1]
    assert set(result.segments["segment"]) == {
        "ProductCD", "card4", "card6", "DeviceType", "has_identity", "hour", "amount_band",
    }
    product = result.segments.query("segment == 'ProductCD'")
    w = product.loc[product["group"].eq("W")].iloc[0]
    assert w["transactions"] == 3 and w["fraud"] == 2 and w["legitimate"] == 1
    assert w["miss_rate"] == w["false_positive_rate"] == 1
    missing = product.loc[product["is_missing"]].iloc[0]
    assert missing["false_positives"] == 1 and missing["share_of_false_positives"] == .5
    assert np.isnan(missing["miss_rate"])
    profile = result.fraud_profile.set_index("outcome")
    assert profile.loc["Missed", "product_w_share"] == 1
    assert profile.loc["Missed", "identity_known"] == 1
    assert profile.loc["Missed", "identity_unavailable_share"] == 1


def test_saved_decisions_override_scores_and_small_support_is_explicit(cohort):
    transactions, predictions = cohort
    decisions = pd.DataFrame({"TransactionID": ["06", "05", "04", "03", "02", "01"],
                              "flagged": [True, False, False, True, False, False]})
    result = analyze_errors(transactions, predictions, decisions=decisions, min_support=3, top_n=0)
    assert result.false_negatives.iloc[0]["fraud_dollars_missed"] == 150
    assert result.false_positives.iloc[0]["legitimate_flagged"] == 1
    assert result.false_positives.iloc[0]["legitimate_value_flagged"] == 0
    assert result.highest_missed.empty
    assert result.segments["low_legitimate_support"].all()
    assert result.segments["false_positive_rate"].isna().all()
    with pytest.raises(ValueError, match="exactly one"):
        analyze_errors(transactions, predictions, threshold=.5, decisions=decisions)


@pytest.mark.parametrize("change,message", [
    (lambda df: df.iloc[:-1], "values do not match"),
    (lambda df: df.assign(TransactionID=["x", "06", "02", "01", "05", "03"]), "values do not match"),
    (lambda df: df.assign(TransactionID=["04", "04", "02", "01", "05", "03"]), "duplicate"),
    (lambda df: df.assign(TransactionID=[None, "06", "02", "01", "05", "03"]), "missing"),
    (lambda df: df.assign(fraud_score=np.inf), "finite"),
])
def test_rejects_invalid_prediction_alignment(cohort, change, message):
    transactions, predictions = cohort
    with pytest.raises(ValueError, match=message):
        analyze_errors(transactions, change(predictions), threshold=.5)


def test_validates_transaction_ids_amounts_labels_and_saved_flags(cohort):
    transactions, predictions = cohort
    with pytest.raises(ValueError, match="duplicate"):
        analyze_errors(transactions.assign(TransactionID="same"), predictions, threshold=.5)
    with pytest.raises(ValueError, match="nonnegative"):
        analyze_errors(transactions.assign(TransactionAmt=-1), predictions, threshold=.5)
    with pytest.raises(ValueError, match="0/1"):
        analyze_errors(transactions.assign(isFraud=2), predictions, threshold=.5)
    with pytest.raises(ValueError, match="0/1"):
        analyze_errors(transactions, predictions, decisions=predictions.assign(flagged=None))


def test_zero_denominators_without_fraud(cohort):
    transactions, predictions = cohort
    result = analyze_errors(transactions.assign(isFraud=0), predictions, threshold=.5)
    assert np.isnan(result.false_negatives.iloc[0]["miss_rate"])
    assert np.isnan(result.false_negatives.iloc[0]["fraud_dollar_share_missed"])
    assert result.highest_missed.empty


def test_cli_writes_tables_and_figures_from_explicit_files(cohort, tmp_path):
    transactions, predictions = cohort
    tx_path, pred_path, out = tmp_path / "tx.csv", tmp_path / "pred.csv", tmp_path / "reports"
    transactions.to_csv(tx_path, index=False)
    predictions.to_csv(pred_path, index=False)
    argv = ["--transactions", str(tx_path), "--predictions", str(pred_path), "--threshold", "0.5",
            "--period", "Synthetic fixture", "--min-support", "1", "--out", str(out)]
    cli.main(argv)
    for file in ("false_negative_summary.csv", "false_positive_summary.csv", "segment_errors.csv",
                 "caught_vs_missed_profile.csv", "highest_value_missed.csv", "analysis_metadata.json"):
        assert (out / file).is_file()
    for file in ("fraud_dollars_caught_vs_missed", "errors_by_card4", "errors_by_productcd",
                 "errors_by_hour", "errors_by_amount_band", "identity_caught_vs_missed"):
        assert (out / f"{file}.png").read_bytes().startswith(b"\x89PNG")
    allowlist = tmp_path / "valid.csv"
    transactions.iloc[:-1][["TransactionID"]].to_csv(allowlist, index=False)
    with pytest.raises(SystemExit) as err:
        cli.main(argv + ["--validation-ids", str(allowlist)])
    assert err.value.code == 2
