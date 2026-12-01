"""TreeSHAP attribution helpers (Oct Task #18)."""
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from fraud import explain


def test_shap_sums_to_raw_margin_and_finds_signal():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"V1": rng.normal(size=3000), "C1": rng.normal(size=3000), "card1": rng.normal(size=3000)})
    y = (X["V1"] + 0.1 * rng.normal(size=3000) > 1.5).astype(int)
    b = xgb.train({"objective": "binary:logistic", "max_depth": 3}, xgb.DMatrix(X, label=y), 30)
    s = explain.shap_values(b, X, batch=1000)
    margin = b.predict(xgb.DMatrix(X), output_margin=True)
    assert np.allclose(s.sum(axis=1), margin, atol=1e-4)
    imp = explain.global_importance(s)
    assert imp.index[0] == "V1" and imp.loc["V1", "family"] == "Vesta features (V)"
    fam = explain.family_importance(imp)
    assert abs(fam["share"].sum() - 1) < 1e-9
    r = explain.top_reasons(s, k=2)
    assert list(r.columns[:2]) == ["reason_1", "reason_2"]
    assert explain.reason_frequency(r[y.values == 1]).index[0] == "Vesta features (V)"  # frauds are flagged by V1


def test_family_mapping():
    cases = {"TransactionAmt": "Amount", "amt_cents": "Amount", "card1_freq": "Card", "D15_norm": "Time deltas (D)",
             "P_emaildomain": "Email", "id_31": "Device / identity", "DeviceInfo_freq": "Device / identity",
             "C13": "Counts (C)", "M4": "Match checks (M)", "addr1": "Address", "hour": "Time of day"}
    assert {k: explain.family_of(k) for k in cases} == cases


def test_reason_code_mapping():
    cases = {
        "C13": "LINKED_ACTIVITY",
        "D15_norm": "ACCOUNT_TIMING",
        "DeviceInfo_freq": "DEVICE_BROWSER",
        "id-31": "DEVICE_BROWSER",
        "amt_log": "TRANSACTION_AMOUNT",
        "card1_freq": "CARD_CHARACTERISTICS",
        "dist1": "ADDRESS_CHARACTERISTICS",
        "R_emaildomain_freq": "EMAIL_CHARACTERISTICS",
        "ProductCD": "PRODUCT_CHANNEL",
        "has_identity": "IDENTITY_INFORMATION",
        "id_17": "IDENTITY_INFORMATION",
        "M4": "MATCH_CHECKS",
        "hour": "TIME_OF_DAY",
        "V258": "VESTA_INDICATORS",
        "new_feature": "UNKNOWN_FEATURES",
    }
    assert {name: explain.reason_code_for_feature(name) for name in cases} == cases
    assert set(cases.values()) == explain.REASON_DESCRIPTIONS.keys()


def test_reason_codes_rank_net_positive_families_and_serialize():
    shap = pd.DataFrame({
        "C1": [3.0, 2.0, -1.0],
        "C2": [-1.75, -2.0, 0.0],
        "DeviceInfo": [0.75, 0.0, -1.0],
        "id_31_freq": [0.75, -1.0, 0.0],
        "has_identity": [1.25, -0.5, 0.0],
        "new_feature": [0.25, 0.5, 0.0],
        "other_feature": [0.0, 0.25, 0.0],
        "bias": [99.0, 99.0, 99.0],
    }, index=[7, 7, 3])
    reasons = explain.reason_codes(shap)
    assert [(r["code"], r["shap_contribution"]) for r in reasons[0]] == [
        ("DEVICE_BROWSER", 1.5), ("IDENTITY_INFORMATION", 1.25), ("LINKED_ACTIVITY", 1.25),
    ]
    assert reasons[1] == [{
        "code": "UNKNOWN_FEATURES",
        "description": explain.REASON_DESCRIPTIONS["UNKNOWN_FEATURES"],
        "shap_contribution": 0.75,
    }]
    assert reasons[2] == []
    assert explain.reason_codes(shap, k=1) == [row[:1] for row in reasons]
    assert explain.reason_codes(shap[["bias"]]) == [[], [], []]
    assert json.loads(json.dumps(reasons, allow_nan=False)) == reasons


def test_shap_uses_early_stopped_prediction_range_and_explicit_override():
    X = pd.DataFrame({"C1": np.arange(200, dtype=float), "card1": ["a", "b"] * 100})
    X["card1"] = X["card1"].astype("category")
    matrix = xgb.DMatrix(X, label=X["C1"] >= 100, enable_categorical=True)
    booster = xgb.train(
        {"objective": "binary:logistic", "tree_method": "hist", "disable_default_eval_metric": 1},
        matrix, num_boost_round=10, evals=[(matrix, "valid")],
        custom_metric=lambda predictions, data: ("constant", 1.0),
        early_stopping_rounds=3, verbose_eval=False,
    )
    scoring_range = explain.prediction_iteration_range(booster)
    assert scoring_range == (0, 1)
    assert booster.num_boosted_rounds() > scoring_range[1]
    shap = explain.shap_values(booster, X, batch=70)
    margin = booster.predict(matrix, output_margin=True, iteration_range=scoring_range)
    probability = booster.predict(matrix, iteration_range=scoring_range)
    np.testing.assert_allclose(shap.sum(axis=1), margin, atol=1e-5)
    np.testing.assert_allclose(1 / (1 + np.exp(-shap.sum(axis=1))), probability, atol=1e-6)
    assert not np.allclose(margin, booster.predict(matrix, output_margin=True))

    for custom_range in ((0, 0), (1, 3)):
        custom_shap = explain.shap_values(booster, X, iteration_range=custom_range)
        custom_margin = booster.predict(matrix, output_margin=True, iteration_range=custom_range)
        np.testing.assert_allclose(custom_shap.sum(axis=1), custom_margin, atol=1e-5)


def test_plot_shap_importance_returns_labeled_feature_and_family_figures():
    from matplotlib import pyplot as plt

    from fraud.plots import plot_shap_importance

    shap = pd.DataFrame({"C1": [2.0], "C2": [-1.0], "V1": [1.0], "bias": [99.0]})
    features = explain.global_importance(shap)
    for table, level, labels in (
        (features, "feature", ["C1 (Counts (C))"]),
        (explain.family_importance(features), "family", ["Counts (C)"]),
    ):
        with plt.rc_context({"axes.titlelocation": "center"}):
            fig = plot_shap_importance(table, level=level, model_label="Synthetic XGBoost", top_n=1)
            try:
                ax = fig.axes[0]
                assert ax.get_title() == f"Synthetic XGBoost | SHAP importance by {level}"
                assert ax.get_xlabel() == "Share of mean |SHAP| (%)"
                assert [t.get_text() for t in ax.get_yticklabels()] == labels
            finally:
                plt.close(fig)
