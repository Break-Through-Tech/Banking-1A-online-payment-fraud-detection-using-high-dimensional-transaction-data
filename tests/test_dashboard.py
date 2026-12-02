import json
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from fraud import dashboard_client as module
from fraud.api import Health, MAX_BATCH_SIZE, Prediction
from fraud.dashboard_client import (
    DashboardError,
    ScoringClient,
    flag_label,
    mode_label,
    parse_transactions_csv,
    score_batches,
)
from fraud.dashboard_data import ROOT, load_blind_test_archive, load_validation_archive


def prediction(transaction_id, **updates):
    values = {
        "TransactionID": transaction_id, "fraud_score": 0.5, "fraud_probability": None,
        "expected_loss": None, "flagged": None, "reasons": [], "model_id": "mock", "mode": "mock",
        "policy_status": "unconfigured", "ranking_rule": None, "operating_threshold": None,
    }
    return {**values, **updates}


def test_client_calls_api_and_preserves_unavailable_outputs():
    calls = []

    def respond(request):
        calls.append((request.method, request.url.path))
        if request.url.path == "/health":
            return httpx.Response(200, json={
                "status": "available", "scoring_ready": True, "model_ready": False,
                "model_id": "mock", "mode": "mock", "policy_status": "unconfigured",
            })
        if request.url.path == "/samples":
            return httpx.Response(200, json={
                "synthetic": True, "transactions": [{"TransactionID": "demo", "TransactionAmt": 12}],
            })
        rows = json.loads(request.content)
        return httpx.Response(200, json=[prediction(row["TransactionID"]) for row in rows])

    with ScoringClient(transport=httpx.MockTransport(respond)) as client:
        assert client.health().scoring_ready
        samples = client.samples()
        output = client.score(samples)
    assert calls == [("GET", "/health"), ("GET", "/samples"), ("POST", "/score")]
    assert output[0].TransactionID == "demo"
    assert output[0].fraud_probability is output[0].expected_loss is output[0].flagged is None
    assert flag_label(None) == "Unavailable"
    assert flag_label(False) == "Below review threshold"
    assert mode_label(output[0].mode) == "Mock · simulated scoring"


def test_health_keeps_503_model_status_and_score_errors_are_redacted():
    def respond(request):
        if request.url.path == "/health":
            return httpx.Response(503, json={
                "status": "available", "scoring_ready": False, "model_ready": False,
                "model_id": None, "mode": "model", "policy_status": "unconfigured",
            })
        return httpx.Response(422, json={"detail": "private response context"})

    with ScoringClient(transport=httpx.MockTransport(respond)) as client:
        assert client.health().model_id is None
        with pytest.raises(DashboardError, match="rejected the transaction fields") as caught:
            client.score({"TransactionID": "a", "TransactionAmt": 1})
    assert "private" not in str(caught.value)


@pytest.mark.parametrize("error,message", [(httpx.ReadTimeout, "timed out"), (httpx.ConnectError, "unreachable")])
def test_client_translates_network_failures(error, message):
    def fail(request):
        raise error("internal request detail", request=request)

    with ScoringClient(transport=httpx.MockTransport(fail)) as client:
        with pytest.raises(DashboardError, match=message):
            client.health()


def test_client_rejects_bad_json_wrong_order_and_unlabeled_samples():
    def out_of_order(request):
        return httpx.Response(200, json=[prediction(2), prediction(1)])

    rows = [{"TransactionID": index, "TransactionAmt": 1} for index in (1, 2)]
    with ScoringClient(transport=httpx.MockTransport(out_of_order)) as client:
        with pytest.raises(DashboardError, match="transaction order"):
            client.score(rows)
    with ScoringClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, text="not json"))) as client:
        with pytest.raises(DashboardError, match="invalid JSON"):
            client.health()
    with ScoringClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"transactions": []}))) as client:
        with pytest.raises(DashboardError, match="identify the samples"):
            client.samples()


def test_csv_preserves_ids_and_null_optional_values():
    result = parse_transactions_csv(
        "\ufeffTransactionID,TransactionAmt,card1,DeviceInfo\r\n0008,1.25,  ,NA\r\n0009,0,0023,\r\n".encode("utf-8")
    )
    assert result == [
        {"TransactionID": "0008", "TransactionAmt": 1.25, "card1": None, "DeviceInfo": "NA"},
        {"TransactionID": "0009", "TransactionAmt": 0.0, "card1": "0023", "DeviceInfo": None},
    ]


@pytest.mark.parametrize("payload", [
    b"", b"TransactionID,TransactionAmt\n", b"TransactionID,TransactionID,TransactionAmt\nx,x,1",
    b"id,amount\nx,1", b"TransactionID,TransactionAmt\nx,-2", b"TransactionID,TransactionAmt\nx,inf",
    b"TransactionID,TransactionAmt\nx,1,extra", b'TransactionID,TransactionAmt\nx,"unclosed', b"\xff",
])
def test_invalid_or_empty_csv(payload):
    with pytest.raises(DashboardError):
        parse_transactions_csv(payload)


def test_batch_partitioning_continues_after_failure_and_preserves_positions():
    class Stub:
        def __init__(self):
            self.sizes = []

        def score(self, chunk):
            self.sizes.append(len(chunk))
            if len(self.sizes) == 2:
                raise DashboardError("Batch failed")
            return [Prediction.model_validate(prediction(row["TransactionID"])) for row in chunk]

    client = Stub()
    count = 2 * MAX_BATCH_SIZE + 3
    rows = [{"TransactionID": str(i), "TransactionAmt": 1} for i in range(count)]
    result = score_batches(client, rows)
    assert client.sizes == [100, 100, 3]
    assert len(result.predictions) == 103 and len(result.failures) == 100
    assert [row["input_row"] for row in result.frame()] == list(range(1, count + 1))
    assert result.failures[0] == {"input_row": 101, "TransactionID": "100", "status": "Failed", "error": "Batch failed"}
    assert all(row["flagged"] is None for row in result.predictions)


def test_archive_uses_committed_results_and_optional_history_without_git(tmp_path):
    fallback = load_validation_archive(ROOT, comparison_dir=tmp_path, history_path=tmp_path / "missing.json")
    assert fallback.full.iloc[0]["Model"] == "XGBoost · October tuned"
    assert fallback.full.iloc[0]["AUPRC"] == pytest.approx(0.6817922959016517)
    assert fallback.ensemble.iloc[0]["Model"] == "Log-odds stack"
    assert not fallback.dollars.empty
    assert fallback.history.empty
    assert load_validation_archive(tmp_path).full.empty

    history = tmp_path / "task10.json"
    history.write_text(json.dumps({"paired_validation_auprc": [{
        "seed": 42, "baseline_auprc": .6, "history_auprc": .61, "auprc_gain": .01,
    }]}))
    data = load_validation_archive(ROOT, history_path=history)
    assert data.history_source == "task10.json"
    assert data.history.iloc[0]["history_auprc"] == .61


def test_dashboard_renders_mock_scoring_and_review_tabs(monkeypatch):
    class Stub:
        def __init__(self, url):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def health(self):
            return Health(scoring_ready=True, model_ready=False, model_id="mock", mode="mock",
                          policy_status="unconfigured")

        def samples(self):
            return [{"TransactionID": "synthetic", "TransactionAmt": 8}]

        def score(self, row):
            return [Prediction.model_validate(prediction(row["TransactionID"]))]

    monkeypatch.setattr(module, "ScoringClient", Stub)
    app = AppTest.from_file(str(Path(ROOT) / "src/fraud/dashboard.py"), default_timeout=15).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Review policy", "Sample queue", "Transaction scoring", "Batch scoring", "Model performance",
    ]
    assert any("Mock mode" in el.value for el in app.warning)
    app.selectbox[0].set_value(1).run()
    next(button for button in app.button if button.label == "Score transaction").click().run()
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Simulated score"] == "0.5000"
    assert metrics["Review decision"] == "Unavailable"


def test_policy_archive_preserves_equal_workload_and_frozen_cutoff_counts():
    archive = load_blind_test_archive(ROOT)
    fixed = archive.policies(1, True).set_index("Ranking")
    frozen = archive.policies(1, False).set_index("Ranking")
    assert fixed["Reviews"].tolist() == [868, 868]
    assert frozen["Reviews"].tolist() == [953, 853]
    assert fixed.loc["Expected loss", "Fraud dollars"] == pytest.approx(.391537)
    assert fixed.loc["Fraud probability", "Fraud dollars"] == pytest.approx(.160306, abs=1e-6)


def test_policy_and_sample_queue_work_without_the_api(monkeypatch):
    monkeypatch.setenv("FRAUD_API_URL", "http://127.0.0.1:1")
    app = AppTest.from_file(str(Path(ROOT) / "src/fraud/dashboard.py"), default_timeout=15).run()
    assert not app.exception
    assert any("39.2%" in el.value for el in app.subheader)
    assert any("868 reviews" in el.value and "23.1 percentage points" in el.value for el in app.caption)
    assert any("0 of 1 selected payments" in el.value for el in app.caption)
    next(slider for slider in app.slider if slider.label == "Sample review slots").set_value(6).run()
    assert any("6 of 6 selected payments" in el.value for el in app.caption)
    next(radio for radio in app.radio if radio.label == "How to fill the queue").set_value("Frozen cutoff").run()
    assert any("workload drift" in el.value for el in app.subheader)
    next(radio for radio in app.radio if radio.label == "Rank sample payments by").set_value("Fraud probability").run()
    assert not app.exception
    assert any(el.value.endswith("DEMO-101") for el in app.subheader)
