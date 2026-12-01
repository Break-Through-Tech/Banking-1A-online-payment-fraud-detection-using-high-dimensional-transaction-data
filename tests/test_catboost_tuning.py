"""Smoke test for the CatBoost Optuna sweep (Oct Task #11, Nov Task #8) on small synthetic data."""
import json

import numpy as np
import pandas as pd

from fraud.models import catboost_tuning as tune


def _synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    days = rng.integers(0, 183, n)
    prod = rng.choice(["W", "C", "H", "R", "S"], n)
    email = rng.choice(["gmail.com", "yahoo.com", "anonymous.com", None], n)
    v1 = rng.normal(size=n)
    logit = -2.5 + 1.5 * (prod == "C") + 1.2 * v1 + 0.8 * (email == "anonymous.com")
    return pd.DataFrame({
        "TransactionID": np.arange(3_000_000, 3_000_000 + n),
        "TransactionDT": 86_400 + days * 86_400,
        "isFraud": (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int),
        "TransactionAmt": rng.lognormal(4, 1, n),
        "ProductCD": prod,
        "P_emaildomain": email,
        "V1": np.where(rng.random(n) < 0.2, np.nan, v1),
    })


def _day_rule(df):
    day = (df["TransactionDT"] - df["TransactionDT"].min()) // 86_400
    labels = np.select([day <= 121, day <= 151], ["train", "valid"], "test")
    return pd.Series(labels, index=df.index), "derived:test"


def test_sweep_resumes_and_refits(tmp_path, monkeypatch):
    data = tmp_path / "d.parquet"
    _synthetic().to_parquet(data)
    monkeypatch.setattr(tune.cb, "assign_split", _day_rule)
    monkeypatch.setattr(tune, "MAX_ITERATIONS", 40)
    args = ["--data", str(data), "--sample-rows", "1200", "--storage", f"sqlite:///{tmp_path / 's.db'}",
            "--registry", str(tmp_path / "r.jsonl"), "--report-dir", str(tmp_path / "rep"),
            "--out", str(tmp_path / "summary.json"), "--refit-iterations", "40", "--threads", "1",
            "--in-process-refit"]
    tune.main(args + ["--trials", "2", "--skip-refit"])
    tune.main(args + ["--trials", "1", "--refit-seeds", "1,2"])  # resumes the same study, then refits

    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["trials_total"] == 3
    assert s["best_trial_valid_auprc_on_sample"] > 0
    assert s["refit_seeds"] == [1, 2] and s["refit_valid"]["auprc"]["std"] is not None
    assert s["best_params"]["scale_pos_weight"] <= s["base_spw"] + 1e-9
    assert (tmp_path / "r.jsonl").read_text().count("\n") == 2
    for seed in (1, 2):
        scores = pd.read_parquet(tmp_path / "rep" / f"valid_scores_seed{seed}.parquet")
        assert list(scores.columns) == ["TransactionID", "score"] and len(scores) > 0
    assert (tmp_path / "summary_trials.csv").exists()


def test_refit_only_summary_includes_earlier_seeds(tmp_path, monkeypatch):
    data = tmp_path / "d.parquet"
    _synthetic().to_parquet(data)
    monkeypatch.setattr(tune.cb, "assign_split", _day_rule)
    monkeypatch.setattr(tune, "MAX_ITERATIONS", 40)
    registry = tmp_path / "r.jsonl"
    registry.write_text(json.dumps({"model": "xgboost", "task": "other task", "seed": 9}) + "\n")
    args = ["--data", str(data), "--sample-rows", "1200", "--storage", f"sqlite:///{tmp_path / 's.db'}",
            "--registry", str(registry), "--report-dir", str(tmp_path / "rep"),
            "--out", str(tmp_path / "summary.json"), "--refit-iterations", "40", "--threads", "1",
            "--in-process-refit"]
    tune.main(args + ["--trials", "1", "--refit-seeds", "1"])
    tune.main(args + ["--trials", "0", "--refit-seeds", "2"])  # refit only, like seeds 43 and 44

    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["refit_seeds"] == [1, 2]
    assert len(s["refit_best_iterations"]) == 2
    assert s["refit_valid"]["auprc"]["std"] is not None
