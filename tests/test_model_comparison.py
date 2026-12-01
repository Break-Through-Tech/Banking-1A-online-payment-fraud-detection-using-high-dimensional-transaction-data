import json

import pandas as pd
import pytest

from scripts import generate_model_comparison as report


def test_metric_aliases_preserve_zero_and_missing_fields():
    metrics = {
        "auprc": .61, "recall_at_1pct": .2, "recall_at_5pct_review": 0,
        "dollar_capture": {
            "top1pct": {"fraud_dollar_share": 0, "fraud_dollars_captured": 0},
            "top_5pct": {"fraud_dollar_capture_rate": .6},
        },
        "confusion": {"tn": 10, "fp": 0, "fn": 2, "tp": 3},
    }
    assert report.flatten_metrics(metrics) == {
        "auprc": .61, "recall_at_1pct_review": .2, "recall_at_5pct_review": 0,
        "dollar_share_at_1pct": 0, "dollars_at_1pct": 0, "dollar_share_at_5pct": .6,
        "tn": 10, "fp": 0, "fn": 2, "tp": 3,
    }


def test_seed_summary_preserves_cohorts_and_does_not_average_counts():
    metadata = {"config": "xgb", "label": "XGBoost", "split_id": "split", "family": "xgb",
                "feature_set": "features", "source": "file"}
    rows = [
        {**metadata, "cohort": report.FULL, "validation_rows": 100,
         "seed": seed, "auprc": score, "tn": 70, "threshold": .5}
        for seed, score in ((42, .4), (43, .5), (44, .6))
    ]
    rows.append({**metadata, "cohort": report.JUDGE, "validation_rows": 50, "seed": None, "auprc": .8})
    full, judge = report.summarize_runs(rows)
    assert full["auprc"] == pytest.approx(.5)
    assert full["auprc_sd"] == pytest.approx(.1)
    assert full["seed_count"] == 3
    assert "threshold" not in full and "tn" not in full
    assert judge == rows[-1]


def test_validation_scores_require_a_matching_ap_and_frozen_ids(tmp_path):
    path = tmp_path / "scores.csv"
    pd.DataFrame({
        "TransactionID": [10, 11, 12, 13], "isFraud": [1, 0, 1, 0],
        "TransactionAmt": [12, 34, 56, 78], "fraud_score": [.92, .35, .80, .16],
    }).to_csv(path, index=False)
    y, score, metrics, verified = report.load_scores(path, [10, 11, 12, 13], 1.0, 4)
    assert metrics["auprc"] == 1.0
    assert metrics["confusion"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert metrics["dollar_capture"]["top_1pct"]["fraud_dollars_captured"] == 12
    assert verified == "frozen IDs and AUPRC"
    assert len(y) == len(score) == 4
    with pytest.raises(ValueError, match="frozen validation IDs"):
        report.load_scores(path, [10, 11, 12, 20], 1.0, 4)
    with pytest.raises(ValueError, match="recorded validation AUPRC"):
        report.load_scores(path, [10, 11, 12, 13], .5, 4)


@pytest.mark.parametrize("with_history", [True, False])
def test_generates_figures_and_keeps_sources(tmp_path, monkeypatch, capsys, with_history):
    # Use repository metric fixtures plus a synthetic history file. CI doesn't
    # need the unmerged Task #10 branch or any private prediction exports.
    history = tmp_path / "history.json"
    history.write_text(json.dumps({
        "required_auprc_gain_per_seed": .01,
        "runs": [{
            "split_id": "synthetic", "split_sizes": {"valid": 85044},
            "seed": seed, "feature_set": variant,
            "metrics": {"valid": {"auprc": ap}},
        } for seed in (42, 43, 44) for variant, ap in (("fe_v2", .67), ("fe_v2_history", .66))],
    }))
    if not with_history:
        monkeypatch.setattr(report, "read_history", lambda root, override=None: (None, None))
    rows, gate = report.collect_runs(report.ROOT, history if with_history else None)
    baseline = next(row for row in rows if row["config"] == "lgbm_first")
    assert baseline["auprc"] == pytest.approx(.665335)
    baseline.update(auprc=1.0, validation_rows=4)
    monkeypatch.setattr(report, "collect_runs", lambda root, history=None: (rows, gate))
    scores = tmp_path / "scores"
    scores.mkdir()
    pd.DataFrame({"y_true": [1, 0, 1, 0], "y_score": [.9, .2, .8, .1]}).to_csv(
        scores / "lgbm_first.csv", index=False
    )
    out = tmp_path / "figures"
    original_savefig = report.plt.Figure.savefig

    def low_resolution(figure, path, **kwargs):
        original_savefig(figure, path, **{**kwargs, "dpi": 60})

    monkeypatch.setattr(report.plt.Figure, "savefig", low_resolution)
    report.generate(report.ROOT, out, scores_dir=scores)
    for name in (
        "validation_auprc", "baseline_vs_tuned", "validation_review_recall",
        "validation_dollar_capture", "ensemble_judge_half",
        "validation_precision_recall", "validation_confusions_1", "ensemble_confusions",
    ):
        assert (out / f"{name}.png").read_bytes().startswith(b"\x89PNG")
    table = pd.read_csv(out / "model_comparison_metrics.csv")
    assert set(table["cohort"]) == {report.FULL, report.JUDGE}
    assert table.loc[table["config"] == "lgbm_first", "score_source"].item() == "lgbm_first.csv"
    assert table.loc[table["config"] == "logodds_stack", "source"].item().endswith(".logodds_stack")
    assert (out / "history_by_seed.png").is_file() == with_history
    history_sources = table.loc[table["config"] == "xgb_history", "source"]
    if with_history:
        assert len(history_sources) == 4
        assert history_sources.str.contains("history.json", regex=False).all()
    else:
        assert history_sources.empty
        assert "Skipping history figures and rows" in capsys.readouterr().err
