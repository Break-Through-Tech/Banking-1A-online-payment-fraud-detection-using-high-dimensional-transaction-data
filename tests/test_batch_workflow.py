import csv
from io import BytesIO, StringIO
from pathlib import Path

import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from fraud import dashboard_client
from fraud.api import Health, Prediction
from fraud.dashboard_client import BatchResult, DashboardError, ScoringClient, download_csv
from fraud.dashboard_data import ROOT
from tests.test_dashboard import prediction


def test_status_requests_have_a_short_timeout_and_scoring_keeps_its_timeout():
    timeouts = []

    def respond(request):
        timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(503)

    with ScoringClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(DashboardError):
            client.health()
        with pytest.raises(DashboardError):
            client.samples()
        with pytest.raises(DashboardError):
            client.score({"TransactionID": "x", "TransactionAmt": 1})
    assert timeouts == [2, 2, 15]


def test_csv_download_escapes_formula_like_text_and_retains_selected_order():
    records = [
        {"queue_rank": 1, "TransactionID": " =1+1", "expected_loss": 100.5},
        {"queue_rank": 2, "TransactionID": "0002", "reasons": 'includes "quotes", and commas'},
        {"queue_rank": 3, "TransactionID": "\ttabbed", "expected_loss": 0},
    ]

    rows = list(csv.DictReader(StringIO(download_csv(records))))
    assert [row["queue_rank"] for row in rows] == ["1", "2", "3"]
    assert [row["TransactionID"] for row in rows] == ["' =1+1", "0002", "'\ttabbed"]
    assert [row["expected_loss"] for row in rows] == ["100.5", "", "0"]
    assert rows[1]["reasons"] == 'includes "quotes", and commas'


@pytest.mark.parametrize("updates,message", [
    ({"mode": "mock"}, "real model scores"),
    ({"model_id": "other"}, "changed during scoring"),
    ({"policy_status": "final"}, "changed during scoring"),
    ({"operating_threshold": 99}, "changed during scoring"),
    ({"fraud_probability": None, "expected_loss": None}, "for every payment"),
    ({}, None),
])
def test_batch_queue_has_one_configuration_and_one_complete_ranking(updates, message):
    payment = prediction("id", mode="model", model_id="model", policy_status="provisional",
                         ranking_rule="expected_loss", operating_threshold=107, fraud_probability=.3, expected_loss=40)
    result = BatchResult([payment, {**payment, "TransactionID": "next", **updates}], [])
    blocker = result.queue_blocker()
    if message is None:
        assert blocker is None
    else:
        assert message in blocker
    assert "every row" in BatchResult([payment], [{"input_row": 2}]).queue_blocker()


@pytest.mark.parametrize("mixed_cutoff", [False, True])
def test_dashboard_batch_queue_export_is_gated_by_cutoff(monkeypatch, mixed_cutoff):
    class Stub:
        def __init__(self, url):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def health(self):
            return Health(scoring_ready=True, model_ready=True, model_id="model", mode="model",
                          policy_status="provisional")

        def samples(self):
            return []

        def score(self, rows):
            cutoff = 50 if mixed_cutoff and rows[0]["TransactionID"] == "100" else 107
            return [
                Prediction.model_validate(prediction(
                    row["TransactionID"], mode="model", model_id="model", policy_status="provisional",
                    ranking_rule="expected_loss", operating_threshold=cutoff, fraud_probability=.5,
                    expected_loss=row["TransactionAmt"] / 2, flagged=False,
                )) for row in rows
            ]

    monkeypatch.setattr(dashboard_client, "ScoringClient", Stub)
    body = "TransactionID,TransactionAmt\n" + "".join(f"{row},{row}\n" for row in range(101))
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: BytesIO(body.encode()))
    app = AppTest.from_file(str(Path(ROOT) / "src/fraud/dashboard.py"), default_timeout=15).run()
    next(button for button in app.button if button.label == "Score CSV").click().run()
    assert not app.exception
    labels = [element.proto.label for element in app.get("download_button")]
    assert "Download results CSV" in labels
    assert ("Download review queue CSV" in labels) == (not mixed_cutoff)
    if mixed_cutoff:
        assert any("cutoff changed during scoring" in message.value for message in app.info)
    else:
        assert any("2 of 101 payments selected" in caption.value for caption in app.caption)
        next(entry for entry in app.number_input if entry.label == "Batch review slots").set_value(0).run()
        assert "Download review queue CSV" not in [element.proto.label for element in app.get("download_button")]
