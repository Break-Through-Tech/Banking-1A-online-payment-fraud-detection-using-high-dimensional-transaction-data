"""Archive-backed review policies and a synthetic analyst walkthrough."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from fraud.dashboard_data import BlindTestArchive, ValidationArchive
from fraud.review_queue import prioritize
from fraud.thresholds import expected_loss

RANKINGS = {"Expected loss": "expected_loss", "Fraud probability": "fraud_probability"}
COLORS = ["#127459", "#34699B"]
NAVY = "#18354B"
TEAL = "#147D73"
BLUE = "#2A6398"


def app_header(*, public: bool):
    """Keep the archive and scoring interfaces visually consistent."""
    st.html(Path(__file__).with_name("dashboard.css"))
    mode = "Archived demo" if public else "Local workbench"
    description = (
        "Compare review policies and explore a synthetic analyst queue."
        if public else "Compare review policies, then score payments or build a review queue."
    )
    st.html(
        f'<header class="banking-hero">'
        f'<div class="banking-eyebrow">Banking 1A <span>·</span> Break Through Tech AI Studio</div>'
        f'<span class="banking-mode">{mode}</span>'
        f'<h1>Payment fraud review</h1><p>{description}</p>'
        f'</header>'
    )


def _policy_readout(expected, probability, *, fixed_count: bool):
    cards = (
        ("Expected loss", f"{expected['Fraud dollars']:.1%}", f"{int(expected['Reviews']):,} reviews"),
        ("Fraud probability", f"{probability['Fraud dollars']:.1%}", f"{int(probability['Reviews']):,} reviews"),
    )
    if fixed_count:
        cards += (("Equal workload", f"{int(expected['Reviews']):,}", "reviews per ranking"),)
    else:
        cards += (("Review workload", f"{expected['Review share']:.2%}", "of payments by expected loss"),)
    st.html('<div class="banking-readout" role="group" aria-label="Review policy results">' + "".join(
        f'<div class="banking-stat"><span>{name}</span><strong>{value}</strong><small>{detail}</small></div>'
        for name, value, detail in cards
    ) + '</div>')


def policy_lab(archive: BlindTestArchive | None, root: Path):
    if archive is None:
        st.info("The archived blind-test results are unavailable in this checkout.")
        return

    results, operating = archive.results, archive.operating
    result = st.container()
    with st.container(border=True):
        st.markdown("**Try a different review policy**")
        budget_col, rule_col = st.columns([1, 2])
        budget = budget_col.radio("Daily review target", [1, 5], format_func=lambda value: f"{value}%",
                                  horizontal=True, help="Set the planned share of payments for review.")
        rule = rule_col.radio("How to fill the queue", ["Fixed daily count", "Frozen cutoff"], horizontal=True,
                             help="Compare a daily quota with score thresholds fixed on validation.")
    fixed_count = rule == "Fixed daily count"
    table = archive.policies(budget, fixed_count)
    by_ranking = table.set_index("Ranking")
    expected, probability = by_ranking.loc["Expected loss"], by_ranking.loc["Fraud probability"]
    with result:
        st.caption("Archived evaluation · IEEE-CIS · frozen tuned XGBoost · blind days 152–181")
        if fixed_count:
            st.subheader(f"Expected loss captured {expected['Fraud dollars']:.1%} of fraud dollars")
        else:
            st.subheader("A frozen cutoff lets the review workload drift")
        _policy_readout(expected, probability, fixed_count=fixed_count)
        if fixed_count:
            delta = (expected["Fraud dollars"] - probability["Fraud dollars"]) * 100
            st.caption(f"Both rankings used {int(expected['Reviews']):,} reviews over 30 days. "
                       f"Expected loss captured {delta:.1f} percentage points more fraud dollars. "
                       "Each day’s review count was rounded up.")
        else:
            st.caption("Cutoffs were set on validation. The review counts can differ across rankings.")

    chart = alt.Chart(table).mark_bar(cornerRadiusEnd=4, size=18).encode(
        x=alt.X("Fraud dollars:Q", title="Share of all blind-test fraud dollars captured",
                axis=alt.Axis(format=".0%", values=[0, .2, .4, .6, .8, 1]), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Ranking:N", sort=list(RANKINGS), title=None),
        color=alt.Color("Ranking:N", legend=None, scale=alt.Scale(domain=list(RANKINGS), range=COLORS)),
        tooltip=["Ranking", "Reviews", alt.Tooltip("Fraud dollars:Q", format=".1%"),
                 alt.Tooltip("Precision:Q", format=".1%"),
                 alt.Tooltip("Legit alerts per fraud:Q", format=".2f")],
    ).properties(height=132)
    st.altair_chart(chart.configure_view(stroke=None), width="stretch")
    st.dataframe(table.drop(columns="Legit alerts per fraud"), hide_index=True, width="stretch", column_config={
        **{name: st.column_config.NumberColumn(format="percent")
           for name in ("Review share", "Fraud dollars", "Fraud cases", "Precision")},
        "Reviews/day": st.column_config.NumberColumn(format="%.1f"),
        "Modeled net savings": st.column_config.NumberColumn(format="dollar"),
    })
    costs = operating["costs"]
    st.caption(f"Modeled net savings assumes every reviewed fraud is stopped, a ${costs['review_cost']:g} "
               f"review cost and a ${costs['chargeback_fee']:g} chargeback fee. Costs were placeholders.")

    with st.expander("Inspect weekly workload and the weak segment"):
        weeks = pd.DataFrame(operating["weekly"][f"expected_loss_{budget}pct"])
        weeks["Target"] = budget / 100
        base = alt.Chart(weeks).encode(x=alt.X("week:O", title="Blind-test week"))
        workload = base.mark_line(point=True, color=COLORS[0]).encode(
            y=alt.Y("realized_review_rate:Q", title="Share reviewed", axis=alt.Axis(format=".1%"),
                    scale=alt.Scale(zero=True)),
            tooltip=[alt.Tooltip("week:O", title="Week"), alt.Tooltip("days:Q", title="Days"),
                     alt.Tooltip("realized_review_rate:Q", title="Share reviewed", format=".2%")],
        )
        target = base.mark_line(strokeDash=[5, 4], color=COLORS[1]).encode(y="Target:Q")
        st.altair_chart((workload + target).properties(height=185).configure_view(stroke=None), width="stretch")
        st.caption("Expected-loss cutoff. Dashed line shows the target. Week 5 contains just two days.")
        overlap = archive.robustness["flagged_overlap"]
        overall = archive.robustness["overall"]
        st.write(f"The frozen 5% probability cutoff captured {overall['recall_prob5']:.1%} of fraud cases "
                 f"overall and {overlap['recall_prob5_in_all_flagged']:.1%} within the overlap of "
                 f"product W, missing device type and missing identity ({overlap['rows_in_all_flagged']:,} payments).")

    with st.expander("See how the model performed on later payments"):
        cohort, prevalence, performance = st.columns(3)
        cohort.metric("Payments evaluated", f"{results['test_rows']:,}", border=True)
        prevalence.metric("Fraud prevalence", f"{results['test_frauds'] / results['test_rows']:.2%}", border=True)
        performance.metric("Average precision", f"{results['headline']['auprc']:.3f}", border=True)
        curve = root / "docs/figures/november/blind_test/precision_recall_curve.png"
        if curve.is_file():
            st.image(str(curve), width="stretch")
        st.caption("Source · blind_test_task14.json, operating_points_task16.json and robustness_task19.json")


def _synthetic_payments(chargeback_fee):
    rows = [
        ("DEMO-101", 45.00, 0.84),
        ("DEMO-102", 620.00, 0.38),
        ("DEMO-103", 160.00, 0.56),
        ("DEMO-104", 95.00, 0.09),
        ("DEMO-105", 310.00, 0.17),
        ("DEMO-106", 72.00, 0.04),
    ]
    return [
        {"TransactionID": code, "Amount": amount, "fraud_probability": probability,
         "expected_loss": float(expected_loss(probability, amount, chargeback_fee))}
        for code, amount, probability in rows
    ]


def queue_table(rows):
    order = ["queue_rank", "TransactionID", "selected_for_queue", "Amount", "fraud_probability", "expected_loss"]
    table = pd.DataFrame(rows)
    return st.dataframe(table, hide_index=True, width="stretch",
                        column_order=order + [col for col in table if col not in order], column_config={
        "TransactionID": "Payment",
        "queue_rank": "Queue position",
        "selected_for_queue": "In queue",
        "selected_by_other_ranking": "In alternate queue",
        "fraud_probability": st.column_config.NumberColumn("Fraud probability", format="percent"),
        "expected_loss": st.column_config.NumberColumn("Expected loss", format="dollar"),
        "Amount": st.column_config.NumberColumn("Amount", format="dollar"),
        "flagged": "Above model cutoff",
    })


def queue_walkthrough(archive: BlindTestArchive | None):
    st.header("Work a sample review queue")
    st.caption("Illustrative payments · Choose a ranking and review limit to see which payments move to the front.")
    if archive is None:
        st.info("The archived policy is required for this example’s chargeback cost.")
        return
    fee = archive.operating["costs"]["chargeback_fee"]
    rows = _synthetic_payments(fee)
    method, capacity_col = st.columns(2)
    ranking = method.radio("Rank sample payments by", list(RANKINGS), horizontal=True)
    capacity = capacity_col.slider("Sample review slots", 1, len(rows), 1)
    queue = prioritize(rows, RANKINGS[ranking], capacity)
    alternate, field = next((label, field) for label, field in RANKINGS.items() if label != ranking)
    alternate_ids = {row["TransactionID"] for row in prioritize(rows, field, capacity)[:capacity]}
    for row in queue:
        row["selected_by_other_ranking"] = row["TransactionID"] in alternate_ids
    shared = sum(row["selected_by_other_ranking"] for row in queue[:capacity])
    head = queue[0]
    st.subheader(f"First in line · {head['TransactionID']}")
    st.write(f"{head['fraud_probability']:.0%} assigned fraud probability × "
             f"(${head['Amount']:,.2f} payment + ${fee:g} assumed fee) = ${head['expected_loss']:,.2f} expected loss")
    st.caption(f"{shared} of {capacity} selected payments also appear under {alternate.lower()} ranking.")
    queue_table(queue)


def _chart(chart):
    st.altair_chart(chart.configure_view(stroke=None).configure_axis(labelColor=NAVY, titleColor=NAVY),
                    width="stretch")


def _bar(data, field, title):
    return alt.Chart(data).mark_bar(color=TEAL, cornerRadiusEnd=4).encode(
        x=alt.X(f"{field}:Q", title=title, scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Model:N", sort="-x", title=None),
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip(f"{field}:Q", format=".5f")],
    ).properties(height=max(180, 30 * len(data)))


def _archive_figure(archive, name):
    path = archive.figures / name
    if not path.is_file():
        return False
    st.image(str(path), width="stretch")
    st.caption(f"Source · Task #20 comparison archive · {path.name}")
    return True


def validation_performance(archive: ValidationArchive):
    st.subheader("Full chronological validation")
    st.caption("IEEE-CIS · days 122–151 · archived evaluation · average precision (AUPRC)")
    if not _archive_figure(archive, "validation_auprc.png"):
        if archive.full.empty:
            st.info("Archived AUPRC metrics are unavailable.")
        else:
            _chart(_bar(archive.full, "AUPRC", "Validation AUPRC"))
    if not archive.full.empty:
        st.dataframe(archive.full, hide_index=True, width="stretch", column_config={
            "AUPRC": st.column_config.NumberColumn(format="%.5f"),
            "AUPRC SD": st.column_config.NumberColumn(format="%.5f"),
            "Recall @ 1%": st.column_config.NumberColumn(format="percent"),
            "Recall @ 5%": st.column_config.NumberColumn(format="percent"),
        })
        st.caption("Multi-seed rows show means and sample standard deviations. See Source for each run group.")

    st.subheader("Recall at review budgets")
    if not _archive_figure(archive, "validation_review_recall.png"):
        if archive.full.empty:
            st.info("Archived review-budget recall is unavailable.")
        else:
            recalls = archive.full.melt(id_vars="Model", value_vars=["Recall @ 1%", "Recall @ 5%"],
                                        var_name="Budget", value_name="Recall").dropna()
            if recalls.empty:
                st.info("Archived review-budget recall is unavailable.")
            else:
                _chart(alt.Chart(recalls).mark_bar().encode(
                    x=alt.X("Recall:Q", axis=alt.Axis(format=".0%"), title="Share of fraud cases captured"),
                    y=alt.Y("Model:N", title=None, sort=archive.full["Model"].tolist()),
                    yOffset="Budget:N",
                    color=alt.Color("Budget:N", scale=alt.Scale(range=[BLUE, TEAL])),
                    tooltip=["Model", "Budget", alt.Tooltip("Recall:Q", format=".2%")],
                ).properties(height=max(190, 37 * archive.full["Model"].nunique())))

    st.subheader("Fraud dollar capture")
    if not _archive_figure(archive, "validation_dollar_capture.png"):
        if archive.dollars.empty:
            st.info("Archived fraud dollar capture is unavailable.")
        else:
            _chart(alt.Chart(archive.dollars).mark_line(point=True, strokeWidth=3).encode(
                x=alt.X("Review budget:Q", axis=alt.Axis(format=".0%")),
                y=alt.Y("Dollar capture:Q", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Ranking:N", scale=alt.Scale(range=[BLUE, TEAL])),
                tooltip=[alt.Tooltip("Review budget:Q", format=".1%"), "Ranking",
                         alt.Tooltip("Dollar capture:Q", format=".2%")],
            ).properties(height=275))
            st.caption("October tuned XGBoost · seed 42 · validation days 122–151 · "
                       "results/oct_analysis/operating_points.csv")

    st.subheader("Transaction history experiment")
    history_image = _archive_figure(archive, "history_by_seed.png")
    if archive.history.empty and not history_image:
        st.info("Paired history results are unavailable. Supply the Task #10 JSON or Task #20 comparison directory.")
        st.markdown("[Archived Task #10 validation result](https://github.com/Break-Through-Tech/"
                    "Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/"
                    "blob/55127b504e789ca502497c5700502be4ba458b92/results/xgboost_history_nov_task10.json)")
    elif not archive.history.empty:
        table = archive.history.rename(columns={
            "seed": "Seed", "baseline_auprc": "No history", "history_auprc": "With history", "auprc_gain": "Change",
        })
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            name: st.column_config.NumberColumn(format="%.5f") for name in ("No history", "With history", "Change")
        })
        st.caption(f"November XGBoost paired ablation · validation days 122–151 · source · {archive.history_source}")

    st.subheader("Ensemble judge half")
    st.caption("Held-out validation days 137–151. The ensemble fit on days 122–136.")
    if not _archive_figure(archive, "ensemble_judge_half.png"):
        if archive.ensemble.empty:
            st.info("Archived ensemble judge-half results are unavailable.")
        else:
            _chart(_bar(archive.ensemble, "AUPRC", "Judge-half AUPRC"))
            st.caption("Source · results/ensemble_task17.json · metrics.judge_half")
