import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from scripts import analyze_final_xgboost_shap as analysis


def test_preprocessing_accepts_only_reviewed_code_even_when_module_blob_changes(tmp_path, monkeypatch):
    verified = analysis.verify_preprocessing()
    original = Path(analysis.baseline.__file__)
    assert verified["source_blob"] == analysis.git_blob(original)
    assert verified["reference_commit"] == "48d7595"
    assert verified["compatibility_evidence"]

    modified = tmp_path / original.name
    modified.write_bytes(original.read_bytes() + b"\n# Unrelated module change\n")
    monkeypatch.setattr(analysis.baseline, "__file__", str(modified))
    revised = analysis.verify_preprocessing()
    assert revised["source_blob"] != verified["source_blob"]
    assert revised["algorithm_sha256"] == verified["algorithm_sha256"]


def test_preprocessing_rejects_changed_feature_dependencies(monkeypatch):
    baseline = analysis.baseline
    monkeypatch.setattr(baseline, "SECONDS_PER_DAY", 3600)
    with pytest.raises(ValueError, match="Unverified fe_v2"):
        analysis.verify_preprocessing()


def test_preprocessing_rejects_changed_callback_or_refactored_helper(monkeypatch):
    baseline = analysis.baseline
    dependency = "apply_features_v2" if hasattr(baseline, "apply_features_v2") else "add_features_v2"

    def unverified(*args):
        return args

    monkeypatch.setattr(baseline, dependency, unverified)
    with pytest.raises(ValueError, match="Unverified fe_v2"):
        analysis.verify_preprocessing()


def test_cohorts_preprocessing_exclude_unlisted_rows_and_validation_levels(tmp_path):
    source = pd.DataFrame({
        "TransactionID": [99, 3, 2, 1],
        "TransactionAmt": [999, 30, 20, 10],
        "TransactionDT": [999, 300, 200, 100],
        "card4": ["visa", "unknown", "visa", "visa"],
        "isFraud": [1, 0, 1, 0],
    })
    path = tmp_path / "transactions.parquet"
    source.to_parquet(path)
    (tmp_path / "train_ids.csv").write_text("TransactionID\n1\n2\n")
    (tmp_path / "valid_ids.csv").write_text("TransactionID\n3\n")
    train, valid = analysis.read_cohorts(path, tmp_path, expected_sizes=(2, 1))
    assert train["TransactionID"].tolist() == [1, 2]
    assert valid["TransactionID"].tolist() == [3]
    features = analysis.prepare_validation(train, valid)
    assert features["card4"].cat.categories.tolist() == ["visa"]
    assert features["card4"].isna().all()
    assert "isFraud" not in features and "TransactionID" not in features
    (tmp_path / "valid_ids.csv").write_text("TransactionID\n100\n")
    with pytest.raises(ValueError, match="allowlist"):
        analysis.read_cohorts(path, tmp_path, expected_sizes=(2, 1))


def test_reference_alignment_and_original_array_order(tmp_path):
    path = tmp_path / "scores.parquet"
    ids = pd.Index([2, 5])
    pd.DataFrame({"TransactionID": [5, 2], "score": [0.7, 0.1]}).to_parquet(path)
    np.testing.assert_equal(analysis.reference_scores(path, ids), [0.1, 0.7])
    with pytest.raises(ValueError, match="each validation ID"):
        analysis.reference_scores(path, pd.Index([2, 3]))
    array_path = tmp_path / "scores.npy"
    np.save(array_path, [0.1, 0.7])
    with pytest.raises(ValueError, match="ascending TransactionID"):
        analysis.reference_scores(array_path, ids)
    with pytest.raises(ValueError, match="ascending TransactionID"):
        analysis.reference_scores(array_path, ids[::-1], npy_id_order=True)
    np.testing.assert_equal(analysis.reference_scores(array_path, ids, npy_id_order=True), [0.1, 0.7])


def test_exact_batched_additivity_and_frozen_feature_schema():
    features = pd.DataFrame({
        "C1": np.arange(48, dtype=np.float32),
        "card4": pd.Categorical(["a", "b"] * 24),
    })
    matrix = xgb.DMatrix(features, label=np.arange(48) > 24, enable_categorical=True)
    booster = xgb.train({"objective": "binary:logistic", "nthread": 2}, matrix, num_boost_round=6)
    analysis.validate_schema(booster, features)
    with pytest.raises(ValueError, match="order"):
        analysis.validate_schema(booster, features[["card4", "C1"]])
    with pytest.raises(ValueError, match="categorical"):
        analysis.validate_schema(booster, features.assign(card4=features["card4"].cat.codes))

    positions = np.arange(47, -1, -1)
    first, families, examples, error = analysis.explain_cohort(booster, features, positions, 7, (0, 3))
    second, _, _, _ = analysis.explain_cohort(booster, features, positions, 48, (0, 3))
    pd.testing.assert_frame_equal(first, second)
    assert families["share"].sum() == pytest.approx(1)
    assert error < 1e-5
    assert len(json.loads(json.dumps(examples, allow_nan=False))) == 3
    assert any(examples)
    for row in examples:
        assert len({reason["code"] for reason in row}) == len(row) <= 3
        assert all(reason["shap_contribution"] > 0 for reason in row)
        assert row == sorted(row, key=lambda reason: (-reason["shap_contribution"], reason["code"]))
