"""Streamlit front end for the fraud scoring API."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import nullcontext

import pandas as pd
import streamlit as st

from fraud.dashboard_client import (
    DEFAULT_API_URL,
    DashboardError,
    ScoringClient,
    download_csv,
    flag_label,
    mode_label,
    parse_transactions_csv,
    score_batches,
    validate_transaction,
)
from fraud.dashboard_data import ROOT, load_blind_test_archive, load_validation_archive
from fraud.dashboard_review import (
    RANKINGS,
    app_header,
    policy_lab,
    queue_table,
    queue_walkthrough,
    validation_performance,
)
from fraud.review_queue import prioritize

UNAVAILABLE = "Unavailable"


def _metric_value(value, spec):
    return UNAVAILABLE if value is None else format(value, spec)


def _status_sidebar(url, health, error):
    with st.sidebar:
        st.header("Scoring service")
        st.caption(url)
        st.button("Refresh API status")
        if error:
            st.info("Archive mode · API offline")
            st.caption(error)
        elif not health.scoring_ready:
            st.warning("API connected · scorer unavailable")
        elif health.mode == "mock":
            st.warning("API connected · mock mode")
        else:
            st.success("API connected · model ready")
        if health is not None:
            st.write("Model", health.model_id or UNAVAILABLE)
            st.write("Policy", health.policy_status.capitalize())


def _service_banner(health, error):
    if error:
        st.error(error)
    elif health.mode == "mock":
        st.warning("Mock mode · all scores are simulated and for demonstration only.")
    elif not health.scoring_ready:
        st.warning("The API is reachable. Load a compatible serving bundle to enable scoring.")
    elif health.policy_status == "provisional":
        st.info("The active model uses a provisional operating policy.")


def _overview(health, archive):
    st.subheader("Scoring overview")
    st.write("Review online payments using the fraud scoring API and compare archived IEEE-CIS validation results.")
    ready = health is not None and health.scoring_ready
    cards = st.columns(4)
    cards[0].metric("Scoring service", "Ready" if ready else UNAVAILABLE, border=True)
    cards[1].metric("Active model", (health.model_id if health else None) or UNAVAILABLE, border=True)
    cards[2].metric("Serving mode", ("Mock" if health.mode == "mock" else "Real model") if health else UNAVAILABLE, border=True)
    policy = health.policy_status.capitalize() if health else UNAVAILABLE
    cards[3].metric("Operating policy", "Not set" if policy == "Unconfigured" else policy, border=True)

    st.subheader("Archived validation")
    if archive.full.empty:
        st.info("Full-validation metrics are unavailable in this checkout.")
        return
    best = archive.full.iloc[0]
    left, right = st.columns(2)
    left.metric("Highest archived AUPRC", f"{best['AUPRC']:.4f}", border=True)
    right.metric("Archived configuration", best["Model"], border=True)
    st.caption(f"Full chronological validation · days 122–151 · {best['Seeds']} seed(s) · {best['Source']}. "
               "Archived results are independent of the currently served model.")


def _render_prediction(prediction):
    st.caption(f"{mode_label(prediction.mode)} · {prediction.model_id} · "
               f"{prediction.policy_status.capitalize()} policy")
    if prediction.mode == "mock":
        st.warning("Simulated result · development use only.")
    cols = st.columns(4)
    cols[0].metric("Simulated score" if prediction.mode == "mock" else "Fraud score",
                   _metric_value(prediction.fraud_score, ".4f"), border=True)
    cols[1].metric("Calibrated probability", _metric_value(prediction.fraud_probability, ".2%"), border=True)
    loss = UNAVAILABLE if prediction.expected_loss is None else f"${prediction.expected_loss:,.2f}"
    cols[2].metric("Expected loss", loss, border=True)
    decision = flag_label(prediction.flagged)
    label = {True: "Flagged", False: "Below cutoff"}.get(prediction.flagged, UNAVAILABLE)
    cols[3].metric("Review decision", label, help=decision, border=True)
    if prediction.ranking_rule is not None and prediction.operating_threshold is not None:
        cutoff = prediction.operating_threshold
        if prediction.ranking_rule == "expected_loss":
            cutoff_label = f"${cutoff:,.2f}"
        elif prediction.ranking_rule == "probability":
            cutoff_label = f"{cutoff:.2%}"
        else:
            cutoff_label = f"{cutoff:g}"
        st.caption(f"Ranking rule: {prediction.ranking_rule.replace('_', ' ')} · Cutoff: {cutoff_label}")
    st.subheader("Reasons")
    if not prediction.reasons:
        st.info("No risk-increasing explanation is available for this response.")
    for reason in prediction.reasons:
        reason_col, value_col = st.columns([4, 1])
        reason_col.text(reason.description)
        value_col.caption(f"{reason.code} · +{reason.shap_contribution:.4f} log-odds")


def _transaction_tab(client, health, context):
    st.subheader("Analyze a transaction")
    samples = []
    if client is not None and health is not None and health.scoring_ready:
        try:
            samples = client.samples()
        except DashboardError as exc:
            st.warning(str(exc))
    if samples:
        st.download_button("Download synthetic batch", pd.DataFrame(samples).to_csv(index=False),
                           file_name="synthetic_payments.csv", mime="text/csv", on_click="ignore")
    choices = ["Custom transaction", *(f"Sample {i + 1} · {row['TransactionID']}" for i, row in enumerate(samples))]
    if samples:
        st.caption("Choose a sample, then select Score transaction.")
    selection = st.selectbox("Transaction source", range(len(choices)),
                             index=1 if samples else 0, format_func=choices.__getitem__)
    draft = samples[selection - 1] if selection else {"TransactionID": "", "TransactionAmt": None}
    if selection:
        st.caption("Synthetic input · scored by the active service shown in the sidebar.")
    default = json.dumps(draft, indent=2)
    editor_key = "transaction_" + hashlib.sha256((str(selection) + default).encode()).hexdigest()[:16]
    with st.form("transaction_editor"):
        with st.expander("View or edit sample JSON") if selection else nullcontext():
            editor = st.text_area("Transaction JSON", value=default, key=editor_key, height=210)
        submitted = st.form_submit_button(
            "Score transaction", type="primary", disabled=health is None or not health.scoring_ready,
        )
    state_key = (context, editor)
    if submitted:
        st.session_state.pop("transaction_result", None)
        try:
            row = validate_transaction(json.loads(editor))
            with st.spinner("Scoring transaction…"):
                prediction = client.score(row)[0]
        except json.JSONDecodeError:
            st.error("Enter one valid JSON transaction object.")
        except DashboardError as exc:
            st.error(str(exc))
        else:
            st.session_state.transaction_result = (state_key, prediction)
    saved = st.session_state.get("transaction_result")
    if saved is not None and saved[0] == state_key:
        _render_prediction(saved[1])


def _batch_tab(client, health, context):
    st.subheader("Analyze a batch")
    st.caption("Use a UTF-8 CSV with TransactionID, TransactionAmt, and the active model's required fields.")
    upload = st.file_uploader("Transaction CSV", type=["csv"])
    if upload is None:
        return
    content = upload.getvalue()
    try:
        rows = parse_transactions_csv(content)
    except DashboardError as exc:
        st.error(str(exc))
        return
    st.caption(f"{len(rows):,} transactions · previewing the first {min(len(rows), 20)}")
    st.dataframe(pd.DataFrame(rows[:20]), width="stretch", hide_index=True)

    key = (context, hashlib.sha256(content).hexdigest())
    if st.button("Score CSV", type="primary", disabled=health is None or not health.scoring_ready):
        st.session_state.pop("batch_result", None)
        with st.spinner("Scoring CSV in API batches…"):
            result = score_batches(client, rows)
        st.session_state.batch_result = (key, result)
    saved = st.session_state.get("batch_result")
    if saved is None or saved[0] != key:
        return
    result = saved[1]
    metrics = st.columns(3)
    metrics[0].metric("Scored rows", f"{len(result.predictions):,}", border=True)
    metrics[1].metric("Failed rows", f"{len(result.failures):,}", border=True)
    if result.failures:
        st.warning("Some batches failed. Failed rows include an error and have no score.")
    modes = {(row["mode"], row["model_id"]) for row in result.predictions}
    flags = [r["flagged"] for r in result.predictions if r["flagged"] is not None]
    if len(modes) == 1:
        mode, model_id = next(iter(modes))
        st.caption(f"{mode_label(mode)} · {model_id}")
        if mode == "mock":
            st.warning("The scored rows contain simulated values.")
        metrics[2].metric("Flagged / decisions available",
                          f"{sum(flags):,} / {len(flags):,}" if flags else UNAVAILABLE, border=True)
    elif len(modes) > 1:
        st.warning("The API returned multiple model or mode identifiers. Review the row-level labels.")

    records = result.frame()
    st.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)
    st.download_button("Download results CSV", data=download_csv(records),
                       file_name="transaction_scoring_results.csv", mime="text/csv", on_click="ignore")
    blocker = result.queue_blocker()
    if blocker:
        st.info(blocker)
    else:
        _batch_queue(result.predictions, rows)


def _batch_queue(predictions, rows):
    available = {label: field for label, field in RANKINGS.items()
                 if all(row[field] is not None for row in predictions)}
    st.subheader("Build a review queue from this batch")
    st.caption("Use one CSV per review window. Queue membership reflects the review slots you set below.")
    ranking = st.radio("Rank this batch by", list(available), horizontal=True)
    capacity = st.number_input("Batch review slots", min_value=0, max_value=len(rows),
                               value=min(len(rows), max(1, (len(rows) + 99) // 100)))
    fields = ["input_row", "TransactionID", "fraud_probability", "expected_loss", "flagged", "reasons"]
    ranked = prioritize(
        [{**{field: row[field] for field in fields},
          "Amount": rows[row["input_row"] - 1]["TransactionAmt"]} for row in predictions],
        available[ranking], capacity,
    )
    selected = [row for row in ranked if row["selected_for_queue"]]
    st.caption(f"{len(selected):,} of {len(ranked):,} payments selected for review.")
    queue_table(ranked)
    if selected:
        provenance = {field: predictions[0][field] for field in
                      ("model_id", "policy_status", "ranking_rule", "operating_threshold")}
        export = [{**row, "queue_ranking": available[ranking], **provenance} for row in selected]
        st.download_button("Download review queue CSV", data=download_csv(export),
                           file_name="review_queue.csv", mime="text/csv", on_click="ignore")


def main():
    st.set_page_config(page_title="Banking 1A · Fraud Review", layout="wide")
    app_header(public=False)
    blind = load_blind_test_archive()
    url = os.environ.get("FRAUD_API_URL", DEFAULT_API_URL)
    archive = load_validation_archive(
        comparison_dir=os.environ.get("FRAUD_COMPARISON_DIR"),
        history_path=os.environ.get("FRAUD_HISTORY_RESULTS"),
    )
    try:
        connection = ScoringClient(url)
        error = None
    except DashboardError as exc:
        connection, error = nullcontext(), str(exc)
    with connection as client:
        health = None
        if client is not None:
            try:
                health = client.health()
            except DashboardError as exc:
                error = str(exc)
        _status_sidebar(url, health, error)
        context = (url, health.mode, health.model_id, health.policy_status) if health else (url,)
        policy, walkthrough, transaction, batch, performance = st.tabs(
            ["Review policy", "Sample queue", "Transaction scoring", "Batch scoring", "Model performance"]
        )
        with policy:
            policy_lab(blind, ROOT)
        with walkthrough:
            queue_walkthrough(blind)
        with transaction:
            _service_banner(health, error)
            _transaction_tab(client, health, context)
        with batch:
            _service_banner(health, error)
            _batch_tab(client, health, context)
        with performance:
            _overview(health, archive)
            validation_performance(archive)


if __name__ == "__main__":
    main()
