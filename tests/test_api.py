from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud import api
from fraud.predict import MockPredictor, PredictionInputError


@pytest.fixture(autouse=True)
def clear_scoring_environment(monkeypatch):
    monkeypatch.delenv("FRAUD_MOCK_MODE", raising=False)
    monkeypatch.delenv("FRAUD_MODEL_DIR", raising=False)


class StubPredictor:
    model_id = "test-model"
    policy = SimpleNamespace(status="provisional")
    preprocessor = SimpleNamespace(raw_columns=["TransactionAmt", "card1"])

    def __init__(self):
        self.frames = []

    def score(self, df):
        self.frames.append(df)
        rows = MockPredictor().score(df)
        for row in rows:
            row.update(
                model_id=self.model_id, mode="model", policy_status="provisional",
                ranking_rule="score", operating_threshold=0.5, flagged=True,
                reasons=[{"code": "CARD_CHARACTERISTICS", "description": "Card signal.",
                          "shap_contribution": 0.1}],
            )
        return rows


def test_health_and_single_transaction_response():
    stub = StubPredictor()
    with TestClient(api.create_app(predictor=stub)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "available", "scoring_ready": True, "model_ready": True,
            "model_id": "test-model", "mode": "model", "policy_status": "provisional",
        }
        response = client.post("/score", json={"TransactionID": "0007", "TransactionAmt": "12.5", "card1": 9})
    assert response.status_code == 200
    assert response.json() == [{
        "TransactionID": "0007", "fraud_score": 0.5, "fraud_probability": None,
        "expected_loss": None, "flagged": True, "model_id": "test-model", "mode": "model",
        "policy_status": "provisional", "ranking_rule": "score", "operating_threshold": 0.5,
        "reasons": [{"code": "CARD_CHARACTERISTICS", "description": "Card signal.", "shap_contribution": 0.1}],
    }]
    assert isinstance(stub.frames[0], pd.DataFrame)
    assert stub.frames[0].iloc[0].to_dict() == {"TransactionID": "0007", "TransactionAmt": 12.5, "card1": 9}


def test_batch_preserves_order_nulls_and_scalar_feature_types():
    rows = [
        {"TransactionID": "003", "TransactionAmt": 4, "card1": None, "feature": True},
        {"TransactionID": 9, "TransactionAmt": 7, "card1": 8, "feature": 1},
        {"TransactionID": "003", "TransactionAmt": 10, "card1": 3, "feature": "02"},
    ]
    stub = StubPredictor()
    with TestClient(api.create_app(predictor=stub)) as client:
        response = client.post("/score", json=rows)
        assert response.status_code == 200
        assert [r["TransactionID"] for r in response.json()] == ["003", 9, "003"]
        assert stub.frames[0]["card1"].tolist() == [None, 8, 3]
        features = stub.frames[0]["feature"].tolist()
        assert tuple(map(type, features)) == (bool, int, str)
        assert features == [True, 1, "02"]

        response = client.post("/score", json=[rows[0], {"TransactionID": 2, "TransactionAmt": 3}])
        assert response.status_code == 422
        assert response.json() == {"detail": "Transaction at index 1 is missing columns: card1."}
        assert len(stub.frames) == 1


@pytest.mark.parametrize("body", [
    "", "[]", "{}", "null", "{", "7",
    '{"TransactionID": true, "TransactionAmt": 1}',
    '{"TransactionID": 7.5, "TransactionAmt": 1}',
    '{"TransactionID": "", "TransactionAmt": 1}',
    '{"TransactionID": 7, "TransactionAmt": -1}',
    '{"TransactionID": 7, "TransactionAmt": true}',
    '{"TransactionID": 7, "TransactionAmt": "NaN"}',
    '{"TransactionID": 7, "TransactionAmt": "private-sample-value"}',
    '{"TransactionID": 7, "TransactionAmt": 1, "feature": {"nested": "private-sample-value"}}',
])
def test_invalid_and_empty_requests_are_redacted(body):
    with TestClient(api.create_app(predictor=MockPredictor())) as client:
        response = client.post("/score", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert "TransactionID" in response.json()["detail"]
    assert "private-sample-value" not in response.text
    assert set(response.json()) == {"detail"}


def test_batch_limit_returns_413():
    row = {"TransactionID": 7, "TransactionAmt": 10}
    with TestClient(api.create_app(predictor=MockPredictor())) as client:
        assert client.post("/score", json=[row] * api.MAX_BATCH_SIZE).status_code == 200
        response = client.post("/score", json=[row] * (api.MAX_BATCH_SIZE + 1))
    assert response.status_code == 413
    assert str(api.MAX_BATCH_SIZE) in response.json()["detail"]


def test_missing_artifacts_do_not_enable_mock(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUD_MODEL_DIR", str(tmp_path / "private-missing-path"))
    with TestClient(api.create_app()) as client:
        health = client.get("/health")
        score = client.post("/score", json={"TransactionID": 1, "TransactionAmt": 3})
        assert client.get("/samples").status_code == 200
    assert health.status_code == score.status_code == 503
    assert health.json() == {
        "status": "available", "scoring_ready": False, "model_ready": False,
        "model_id": None, "mode": "model", "policy_status": "unconfigured",
    }
    assert "private-missing-path" not in score.text


def test_real_artifact_loader_runs_once_per_startup(monkeypatch):
    calls = []
    stub = StubPredictor()

    def load(directory):
        calls.append(directory)
        return stub

    monkeypatch.setenv("FRAUD_MODEL_DIR", "configured-bundle")
    monkeypatch.setattr(api, "load_predictor", load)
    with TestClient(api.create_app()) as client:
        for _ in range(2):
            assert client.post("/score", json={"TransactionID": 1, "TransactionAmt": 0, "card1": 9}).status_code == 200
    assert calls == ["configured-bundle"]


def test_explicit_mock_mode_and_synthetic_samples(monkeypatch):
    monkeypatch.setenv("FRAUD_MOCK_MODE", "true")
    monkeypatch.setenv("FRAUD_MODEL_DIR", "unused-bundle")
    monkeypatch.setattr(api, "load_predictor", lambda _: pytest.fail("Mock mode should skip artifact loading"))
    with TestClient(api.create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "available", "scoring_ready": True, "model_ready": False,
            "model_id": "mock", "mode": "mock", "policy_status": "unconfigured",
        }
        samples = client.get("/samples")
        assert samples.status_code == 200
        assert samples.json()["synthetic"] is True
        payload = samples.json()["transactions"]
        assert all(row["TransactionID"].startswith("synthetic-") for row in payload)
        response = client.post("/score", json=payload)
    assert response.status_code == 200
    for result in response.json():
        assert result["mode"] == "mock" and result["fraud_score"] == 0.5 and result["reasons"] == []
        assert all(result[key] is None for key in
                   ("fraud_probability", "expected_loss", "flagged", "ranking_rule", "operating_threshold"))


@pytest.mark.parametrize("failure", ["input", "internal", "invalid_response", "misordered_response"])
def test_prediction_errors_are_classified_and_redacted(failure):
    class FailingPredictor(StubPredictor):
        def score(self, df):
            if failure == "input":
                raise PredictionInputError("Invalid value for numeric feature card1")
            if failure == "internal":
                raise ValueError("private internal context")
            rows = super().score(df)
            if failure == "invalid_response":
                rows[0]["fraud_score"] = float("nan")
                return rows
            return rows[::-1]

    rows = [{"TransactionID": i, "TransactionAmt": 1, "card1": 7} for i in (1, 2)]
    with TestClient(api.create_app(predictor=FailingPredictor())) as client:
        response = client.post("/score", json=rows)
    if failure == "input":
        assert response.status_code == 422
        assert response.json() == {"detail": "Invalid value for numeric feature card1"}
    else:
        assert response.status_code == 500
        assert response.json() == {"detail": "Prediction failed."}


def test_openapi_exposes_request_and_prediction_models():
    with TestClient(api.create_app(predictor=MockPredictor())) as client:
        spec = client.get("/openapi.json").json()
    score = spec["paths"]["/score"]["post"]
    assert {"200", "413", "422", "500", "503"} <= set(score["responses"])
    output = score["responses"]["200"]["content"]["application/json"]["schema"]
    assert output["items"]["$ref"].endswith("/Prediction")
    assert "additionalProperties" in spec["components"]["schemas"]["Transaction"]


def test_invalid_mock_configuration_fails_startup(monkeypatch):
    monkeypatch.setenv("FRAUD_MOCK_MODE", "accidental")
    with pytest.raises(RuntimeError, match="FRAUD_MOCK_MODE"):
        with TestClient(api.create_app()):
            pytest.fail("The service should fail startup for invalid mock configuration")


def test_real_model_synthetic_samples_supply_required_fields():
    with TestClient(api.create_app(predictor=StubPredictor())) as client:
        samples = client.get("/samples").json()
        assert samples["synthetic"] is True
        assert all("card1" in row and row["card1"] is None for row in samples["transactions"])
        scored = client.post("/score", json=samples["transactions"])
        assert scored.status_code == 200
        assert all(row["mode"] == "model" for row in scored.json())
