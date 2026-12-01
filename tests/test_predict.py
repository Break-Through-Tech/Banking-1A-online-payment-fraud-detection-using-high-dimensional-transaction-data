import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from fraud import predict
from fraud.models import xgboost_baseline as xb


@pytest.fixture
def frames():
    train = pd.DataFrame({
        "TransactionID": [1, 2, 3], "TransactionAmt": [5.25, 20.5, 10.0],
        "TransactionDT": [3600, 7200, 10800], "card1": [7, 7, 8],
        "addr1": np.array([10, 10, 11], dtype=np.float32),
        "D1": np.array([0, 1, 2], dtype=np.float32), "ProductCD": ["W", "C", "W"],
        "isFraud": [0, 1, 0],
    })
    valid = pd.DataFrame({
        "TransactionID": [4, 5, 6], "TransactionAmt": [21.05, 99.0, 22.0],
        "TransactionDT": [90000, 91000, 92000], "card1": pd.array([7, 99, None], dtype="Int64"),
        "addr1": np.array([10, 12, None], dtype=np.float32),
        "D1": np.array([1, None, 1], dtype=np.float32), "ProductCD": ["W", "NEW", None],
    }, index=[8, 8, 9])
    return train, valid


def test_preprocessor_matches_training_pipeline_without_refitting(frames, monkeypatch):
    train, valid = frames
    engineered, [other] = xb.add_features_v2(train.copy(), [valid.copy()])
    _, [expected], feature_names, _ = xb.prepare_features(
        engineered, [other], [xb.TARGET, xb.ID_COL, xb.TIME_COL]
    )
    prep = predict.fit_xgboost_preprocessor(train)
    assert prep.feature_names == feature_names
    assert prep.category_levels["ProductCD"] == ["W", "C"]
    assert prep.frequency_maps["card1"] == {"7": 2, "8": 1}

    def forbid_refit(*args, **kwargs):
        pytest.fail("Inference must use the frozen preprocessing")

    monkeypatch.setattr(xb, "fit_frequency_maps", forbid_refit)
    original = valid.copy(deep=True)
    matrix = prep.transform(valid[valid.columns[::-1]])
    pd.testing.assert_frame_equal(matrix, expected, check_dtype=False)
    pd.testing.assert_frame_equal(matrix.iloc[:1], prep.transform(valid.iloc[:1]))
    pd.testing.assert_frame_equal(valid, original)
    assert matrix["card1_freq"].iloc[:2].tolist() == [2.0, 0.0]
    assert pd.isna(matrix["card1_freq"].iloc[2])
    assert pd.isna(matrix["ProductCD"].iloc[1])


class DummyBackend:
    def predict(self, features):
        return np.full(len(features), .75), [[] for _ in features.index]


def test_response_calibration_ranking_and_explicit_mock(frames, monkeypatch):
    train, valid = frames
    prep = predict.fit_xgboost_preprocessor(train)
    base = predict.Predictor(DummyBackend(), prep, model_id="candidate", split_id="chrono")
    unconfigured = predict.score(valid, predictor=base)[0]
    assert unconfigured["mode"] == "model" and unconfigured["fraud_score"] == .75
    assert unconfigured["fraud_probability"] is None and unconfigured["expected_loss"] is None
    assert unconfigured["flagged"] is None and unconfigured["policy_status"] == "unconfigured"

    calibrated = predict.Predictor(
        DummyBackend(), prep, model_id="candidate", split_id="chrono",
        calibration=predict.PlattCalibration(1.0, 0.0), costs=predict.CostConfig(3.0, 2.0),
        policy=predict.OperatingPolicy("provisional", "expected_loss", 25.0),
    )
    rows = calibrated.score(valid)
    assert [r["flagged"] for r in rows] == [False, True, False]
    assert rows[0]["expected_loss"] == pytest.approx(.75 * 24.05)
    assert rows[0]["fraud_probability"] == pytest.approx(.75)
    assert rows[0]["policy_status"] == "provisional"
    assert rows[0]["operating_threshold"] == 25.0
    assert rows[0]["ranking_rule"] == "expected_loss"
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows

    raw_policy = predict.Predictor(DummyBackend(), prep, model_id="candidate", split_id="chrono",
                                   policy=predict.OperatingPolicy("provisional", "score", .75))
    assert raw_policy.score(valid.iloc[:1])[0]["flagged"] is True
    with pytest.raises(ValueError, match="require calibration"):
        predict.Predictor(DummyBackend(), prep, model_id="candidate", split_id="chrono",
                          policy=predict.OperatingPolicy("provisional", "expected_loss", 25))
    with pytest.raises(ValueError, match="explicit chargeback"):
        predict.Predictor(DummyBackend(), prep, model_id="candidate", split_id="chrono",
                          calibration=predict.PlattCalibration(1, 0),
                          policy=predict.OperatingPolicy("provisional", "expected_loss", 25))

    monkeypatch.delenv("FRAUD_MODEL_DIR", raising=False)
    with pytest.raises(predict.ArtifactError, match="FRAUD_MODEL_DIR"):
        predict.score(valid)
    mock = predict.score(valid[[xb.ID_COL, xb.AMOUNT_COL]], mock=True)
    assert all(row["mode"] == "mock" and row["model_id"] == "mock" for row in mock)
    assert all(row["flagged"] is None and row["reasons"] == [] for row in mock)
    assert json.loads(json.dumps(mock, allow_nan=False)) == mock
    assert predict.score(pd.DataFrame(), mock=True) == []


@pytest.mark.parametrize("value", [-1, float("inf"), None, "unavailable", 1j, True])
def test_rejects_invalid_amounts(value):
    with pytest.raises(ValueError, match="TransactionAmt"):
        predict.score(pd.DataFrame({"TransactionID": [1], "TransactionAmt": [value]}), mock=True)


def test_missing_columns_empty_input_and_explicit_modes(frames, tmp_path):
    train, valid = frames
    scorer = predict.Predictor(DummyBackend(), predict.fit_xgboost_preprocessor(train),
                               model_id="candidate", split_id="chrono")
    assert scorer.score(pd.DataFrame()) == []
    with pytest.raises(ValueError, match="Missing required columns: card1"):
        scorer.score(valid.drop(columns="card1"))
    with pytest.raises(ValueError, match="TransactionDT must be present"):
        scorer.score(valid.assign(TransactionDT=None))
    with pytest.raises(ValueError, match="Pass one"):
        predict.score(valid, artifact_dir=tmp_path, mock=True)
    with pytest.raises(predict.ArtifactError, match="Unable to load"):
        predict.score(valid, artifact_dir=tmp_path)


def test_serving_rejects_the_training_only_history_feature_set(frames):
    train, _ = frames
    assert "fe_v2_history" in xb.FEATURE_SETS
    with pytest.raises(ValueError, match="Unsupported XGBoost feature set"):
        predict.fit_xgboost_preprocessor(train, feature_set="fe_v2_history")
    preprocessor = predict.fit_xgboost_preprocessor(train, feature_set="raw_all_v1")
    with pytest.raises(ValueError, match="Unsupported XGBoost feature set"):
        replace(preprocessor, feature_set="fe_v2_history")


def test_roundtrip_artifact_iteration_alignment_and_integrity(frames, tmp_path, monkeypatch):
    train, valid = frames
    prep = predict.fit_xgboost_preprocessor(train)

    class BoosterDouble:
        feature_names = prep.feature_names
        feature_types = ["c" if col in prep.category_levels else "float" for col in feature_names]
        calls = []

        def save_config(self):
            return json.dumps({"learner": {"objective": {"name": "binary:logistic"},
                                           "gradient_booster": {"name": "gbtree"}}})

        def attr(self, key):
            return "1640" if key == "best_iteration" else None

        def num_boosted_rounds(self):
            return 1741

        def save_model(self, path):
            path.write_bytes(b"TEST DOUBLE, NOT A FITTED MODEL")

        def load_model(self, path):
            assert path.read_bytes() == b"TEST DOUBLE, NOT A FITTED MODEL"

        def __getitem__(self, requested):
            self.calls.append(("shap_range", requested.start, requested.stop))
            return self

        def predict(self, matrix, *, iteration_range=None, pred_contribs=False):
            if pred_contribs:
                shap = np.zeros((matrix.num_row(), len(self.feature_names) + 1))
                shap[:, self.feature_names.index("card1")] = 1.0
                shap[:, -1] = np.log(3.0) - 1.0
                return shap
            self.calls.append(("score_range", *iteration_range))
            return np.full(matrix.num_row(), .75)

    monkeypatch.setattr(predict.xgb, "Booster", BoosterDouble)
    directory = predict.save_xgboost_artifact(
        tmp_path / "export", BoosterDouble(), prep, model_id="candidate", split_id="chrono",
        calibration=predict.PlattCalibration(1, 0), costs=predict.CostConfig(3, 2),
        policy=predict.OperatingPolicy("provisional", "probability", .5), metadata={"version": "test"},
    )
    manifest_path = directory / predict.MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())
    assert manifest["iteration_range"] == [0, 1641]
    assert manifest["metadata"] == {"version": "test"}
    loaded = predict.load_predictor(directory)
    monkeypatch.setenv("FRAUD_MODEL_DIR", str(directory))
    result = predict.score(valid)
    assert loaded.calibration == predict.PlattCalibration(1, 0)
    assert loaded.split_id == "chrono"
    assert result[0]["reasons"][0]["code"] == "CARD_CHARACTERISTICS"
    assert BoosterDouble.calls == [("score_range", 0, 1641), ("shap_range", 0, 1641)]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    with pytest.raises(ValueError, match="feature order"):
        loaded.backend.predict(prep.transform(valid).iloc[:, ::-1])

    manifest["preprocessing"]["feature_names"].reverse()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(predict.ArtifactError, match="ordering"):
        predict.load_predictor(directory)
    manifest["preprocessing"]["feature_names"].reverse()
    manifest_path.write_text(json.dumps(manifest))
    (directory / predict.MODEL_FILE).write_bytes(b"changed")
    with pytest.raises(predict.ArtifactError, match="checksum"):
        predict.load_predictor(directory)
