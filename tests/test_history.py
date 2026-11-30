import json

import numpy as np
import pandas as pd
import pytest

from fraud.history import HISTORY_SET, WINDOW_SECONDS, transaction_history
from fraud.models import xgboost_history as experiment


def transactions(timestamps, amounts):
    timestamps = np.asarray(timestamps)
    return pd.DataFrame({
        "TransactionDT": timestamps,
        "TransactionAmt": amounts,
        "card1": 100,
        "addr1": 200,
        "D1": timestamps // 86_400,
    })


@pytest.mark.parametrize("window,seconds", WINDOW_SECONDS.items())
def test_includes_exact_lower_window_boundary(window, seconds):
    frame = transactions([0, 1, 2, seconds + 1], [10, 20, 30, 40])
    result = transaction_history(frame).iloc[-1]
    assert result[f"history_count_{window}"] == 2
    assert result[f"history_amount_sum_{window}"] == 50


def test_timestamps_tie_and_unsorted_rows_preserve_alignment():
    frame = transactions([20, 10, 20, 15, 5, 5], [40, 20, 60, 30, 10, 0])
    frame.index = [9, 2, 9, 4, 8, 8]
    frame["isFraud"] = [1, 0, 1, 0, 0, 1]
    result = transaction_history(frame)
    pd.testing.assert_frame_equal(result, transaction_history(frame.drop(columns="isFraud")))
    assert result.index.equals(frame.index)
    np.testing.assert_array_equal(result["history_count_1h"], [4, 2, 4, 3, 0, 0])
    np.testing.assert_array_equal(result["history_amount_sum_1h"], [60, 10, 60, 30, 0, 0])
    np.testing.assert_allclose(result["history_seconds_since_previous"], [5, 5, 5, 5, np.nan, np.nan])
    np.testing.assert_allclose(result["history_amount_to_mean"], [40 / 15, 4, 4, 3, np.nan, np.nan])


def test_future_changes_do_not_change_earlier_history():
    frame = transactions([40, 10, 30, 20, 50], [40, 10, 30, 20, 50])
    earlier = frame["TransactionDT"] <= 30
    expected = transaction_history(frame.loc[earlier])

    changed = frame.copy()
    changed.loc[~earlier, "TransactionAmt"] = [4_000, 5_000]
    changed.loc[~earlier, "TransactionDT"] = [35, 45]
    changed.loc[4, "card1"] = 999

    pd.testing.assert_frame_equal(transaction_history(frame).loc[earlier], expected)
    pd.testing.assert_frame_equal(transaction_history(changed).loc[earlier], expected)


def test_missing_proxy_components_never_link_rows():
    frame = transactions(range(8), range(8)).astype({"card1": "Int64", "addr1": "Int64", "D1": "Int64"})
    for column, rows in (("card1", [1, 2]), ("addr1", [3, 4]), ("D1", [5, 6])):
        frame.loc[rows, column] = pd.NA
    result = transaction_history(frame)
    assert result.iloc[1:7].isna().all().all()
    assert result.iloc[-1]["history_count_1h"] == 1
    assert np.isnan(result.iloc[-1]["history_amount_to_mean"])  # zero prior mean


def test_proxy_anchor_matches_investigation_and_missing_amount_still_counts():
    frame = transactions([0, 86_401, 86_402, 86_403, 86_404], [8, 12, np.nan, 10, 20])
    frame["D1"] = [0, 0.5, 0.5, 0, 0.5]
    result = transaction_history(frame)
    np.testing.assert_array_equal(result["history_count_7d"], [0, 1, 2, 0, 3])
    assert result.iloc[-1]["history_amount_sum_7d"] == 20
    assert result.iloc[-1]["history_amount_to_mean"] == 2


def test_paired_runner_uses_only_train_valid(tmp_path, monkeypatch):
    frame = transactions(np.arange(61), (np.arange(61) % 10 + 1).astype(float))
    frame["TransactionID"] = np.arange(61, dtype=np.int32)
    frame["isFraud"] = np.arange(61) % 2
    frame["ProductCD"] = "W"
    frame.loc[40, "TransactionDT"] = frame.loc[39, "TransactionDT"]
    data = tmp_path / "example.parquet"
    frame.to_parquet(data, index=False)
    for name, ids in (("train", range(40)), ("valid", range(40, 60))):
        pd.DataFrame({"TransactionID": ids}).to_csv(tmp_path / f"{name}_ids.csv", index=False)
    # No test manifest. The last row is outside both allowlists.
    loaded, split = experiment.load_train_valid(data, tmp_path)
    assert loaded["TransactionID"].tolist() == list(range(60))
    assert split.value_counts().to_dict() == {"train": 40, "valid": 20}
    monkeypatch.setattr(experiment, "load_train_valid", lambda path: (loaded, split))
    prepare_features = experiment.xb.prepare_features

    def check_history(train, others, drop):
        if "history_count_1h" in train:
            valid = others[0]
            # The validation row tied with the last train row excludes it.
            # The next validation row sees both members of the earlier batch.
            assert valid["history_count_1h"].iloc[:2].tolist() == [39, 41]
        return prepare_features(train, others, drop)

    monkeypatch.setattr(experiment.xb, "prepare_features", check_history)
    monkeypatch.setattr(experiment, "MAX_ROUNDS", 2)
    monkeypatch.setattr(experiment, "EARLY_STOP", 1)
    registry, output = tmp_path / "registry.jsonl", tmp_path / "summary.json"
    experiment.main(["--data", str(data), "--registry", str(registry), "--out", str(output)])
    result = json.loads(output.read_text())
    assert result["refit_seeds"] == [42, 43, 44]
    assert result["split_sizes"] == {"train": 40, "valid": 20}
    entries = [json.loads(line) for line in registry.read_text().splitlines()]
    assert entries == result["runs"]
    for baseline, history in zip(entries[::2], entries[1::2]):
        assert baseline["feature_set"] == "fe_v2"
        assert history["feature_set"] == HISTORY_SET
        assert baseline["params"] == history["params"]
        assert baseline["n_features"] + 8 == history["n_features"]
        assert set(history["metrics"]) == {"valid"}
        assert history["data_file"] == data.name
        assert "xgboost" in history["library_versions"]
        assert (history["max_rounds"], history["early_stopping_rounds"]) == (2, 1)

    paired = result["paired_validation_auprc"]
    assert [row["seed"] for row in paired] == [42, 43, 44]
    for variant, key in (("fe_v2", "baseline_auprc"), (HISTORY_SET, "history_auprc")):
        values = [row[key] for row in paired]
        assert result["refit_valid"][variant]["auprc"] == {
            "mean": np.mean(values), "std": np.std(values, ddof=1),
        }
    gains = [row["history_auprc"] - row["baseline_auprc"] for row in paired]
    assert [row["auprc_gain"] for row in paired] == gains
    assert result["mean_auprc_gain"] == np.mean(gains)

    # A strong mean gain cannot compensate for one seed missing the gate.
    for baseline, history, gain in zip(entries[::2], entries[1::2], [0.01, 0.03, 0.0]):
        baseline["metrics"]["valid"]["auprc"] = 0.5
        history["metrics"]["valid"]["auprc"] = 0.5 + gain
    assert experiment.summarize(entries)["retain_for_final_model_consideration"] is False
    entries[-1]["metrics"]["valid"]["auprc"] = 0.51
    assert experiment.summarize(entries)["retain_for_final_model_consideration"] is True
