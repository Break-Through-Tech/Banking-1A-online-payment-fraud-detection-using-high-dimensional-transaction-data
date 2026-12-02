"""Read archived validation metrics for display without scoring any transactions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COMPARISON_DIR = Path("docs/figures/november/model_comparison")
HISTORY_RESULT = Path("results/xgboost_history_nov_task10.json")
RECALL_KEYS = ("recall_at_1pct_review", "recall_at_5pct_review")
ENSEMBLE_LABELS = {
    "xgb": "XGBoost input", "lgbm": "LightGBM input", "cat": "CatBoost input",
    "rank_average": "Rank average", "rank_stack": "Rank stack",
    "logodds_average": "Log-odds average", "logodds_stack": "Log-odds stack",
}


@dataclass
class ValidationArchive:
    full: pd.DataFrame
    dollars: pd.DataFrame
    history: pd.DataFrame
    history_source: str | None
    ensemble: pd.DataFrame
    figures: Path


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeError, ValueError):
        return pd.DataFrame()


def _from_runs(label, runs, source):
    metrics = [run.get("metrics", {}).get("valid", {}) for run in runs]
    auprc = [m["auprc"] for m in metrics if "auprc" in m]
    if not auprc:
        return None
    row = {
        "Model": label, "AUPRC": mean(auprc), "Seeds": len(auprc),
        "AUPRC SD": stdev(auprc) if len(auprc) > 1 else None, "Source": source,
    }
    for rate, key in zip((1, 5), RECALL_KEYS, strict=True):
        values = [m[key] for m in metrics if key in m]
        row[f"Recall @ {rate}%"] = mean(values) if len(values) == len(metrics) else None
    return row


def _full_validation(root):
    registry_path = root / "results/registry.jsonl"
    try:
        registry = [json.loads(line) for line in registry_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        registry = []

    groups = [
        ("XGBoost · October tuned", "Oct #8 tuned", "fe_v2", None),
        ("XGBoost · engineered baseline", "#19 baseline", "fe_v2", None),
        ("XGBoost · raw baseline", "#19 baseline", "raw_all_v1", None),
        ("MLP · focal loss", "Oct #14 DL baseline", "fe_v2", "focal"),
    ]
    configs = []
    for label, task, features, loss in groups:
        runs = [row for row in registry if row.get("task") == task and row.get("feature_set") == features
                and (loss is None or row.get("params", {}).get("loss") == loss)]
        configs.append(_from_runs(label, runs, "results/registry.jsonl"))

    for label, filename in (
        ("CatBoost · baseline", "catboost_task20.json"),
        ("LightGBM · baseline", "lightgbm_task18.json"),
        ("FT-Transformer", "ft_transformer_task15.json"),
    ):
        configs.append(_from_runs(label, [_json(root / "results" / filename)], f"results/{filename}"))

    classical = _json(root / "results/linear_rf_task17.json")
    for key, label in (("logistic_regression", "Logistic regression"), ("random_forest", "Random forest")):
        configs.append(_from_runs(label, [classical.get(key, {})], "results/linear_rf_task17.json"))

    tuned = _json(root / "results/lightgbm_optuna_task10.json").get("refined_tuned", {})
    if "auprc" in tuned:
        configs.append({
            "Model": "LightGBM · refined tuning", "AUPRC": tuned["auprc"], "Seeds": 1, "AUPRC SD": None,
            "Recall @ 1%": tuned.get("recall_at_1pct"), "Recall @ 5%": tuned.get("recall_at_5pct"),
            "Source": "results/lightgbm_optuna_task10.json",
        })
    table = pd.DataFrame([row for row in configs if row is not None])
    return table.sort_values("AUPRC", ascending=False) if not table.empty else table


def _history(root, figures, history_path):
    path = history_path or root / HISTORY_RESULT
    summary = _json(path)
    rows = summary.get("paired_validation_auprc", [])
    fields = {"seed", "baseline_auprc", "history_auprc", "auprc_gain"}
    if rows and all(fields <= row.keys() for row in rows):
        return pd.DataFrame(rows)[["seed", "baseline_auprc", "history_auprc", "auprc_gain"]], path.name

    table = _csv(figures / "model_comparison_metrics.csv")
    if {"config", "statistic", "seed", "auprc"} <= set(table):
        runs = table.loc[(table["statistic"] == "single seed") &
                         table["config"].isin(("xgb_no_history", "xgb_history"))]
        if not runs.empty:
            pairs = runs.pivot_table(index="seed", columns="config", values="auprc", aggfunc="first")
            if {"xgb_no_history", "xgb_history"} <= set(pairs):
                pairs = pairs.dropna().rename(columns={"xgb_no_history": "baseline_auprc",
                                                       "xgb_history": "history_auprc"})
                pairs["auprc_gain"] = pairs["history_auprc"] - pairs["baseline_auprc"]
                return pairs.reset_index(), "Task #20 model_comparison_metrics.csv"
    return pd.DataFrame(), None


def load_validation_archive(root=ROOT, *, comparison_dir=None, history_path=None) -> ValidationArchive:
    root = Path(root)
    figures = Path(comparison_dir) if comparison_dir else root / COMPARISON_DIR
    dollars = _csv(root / "results/oct_analysis/operating_points.csv")
    required = {"review_rate", "strategy", "fraud_dollar_share"}
    if not required <= set(dollars):
        dollars = pd.DataFrame()
    else:
        dollars = dollars[list(sorted(required))].rename(columns={
            "review_rate": "Review budget", "strategy": "Ranking", "fraud_dollar_share": "Dollar capture",
        })
        dollars["Ranking"] = dollars["Ranking"].map({"score": "Calibrated score", "expected_loss": "Expected loss"})

    history, history_source = _history(root, figures, Path(history_path) if history_path else None)
    pairs = _json(root / "results/ensemble_task17.json").get("metrics", {}).get("judge_half", {})
    ensemble = pd.DataFrame([
        {"Model": ENSEMBLE_LABELS.get(key, key), "AUPRC": value["auprc"]}
        for key, value in pairs.items() if "auprc" in value
    ])
    if not ensemble.empty:
        ensemble = ensemble.sort_values("AUPRC", ascending=False)
    return ValidationArchive(_full_validation(root), dollars, history, history_source, ensemble, figures)


@dataclass(frozen=True)
class BlindTestArchive:
    """The aggregate evidence committed after the frozen blind scoring run."""

    results: dict
    operating: dict
    robustness: dict

    def policies(self, budget: int, fixed_count: bool) -> pd.DataFrame:
        daily = self.operating["fixed_daily_count_comparison"]
        rows = []
        for entry in self.operating["frozen_thresholds"]:
            name = entry["policy"]
            ranking, rate = name.rsplit("_", 1)
            if rate != f"{budget}pct":
                continue
            result = daily[name] if fixed_count else entry["test"]
            rows.append({
                "Ranking": {"expected_loss": "Expected loss", "score": "Fraud probability"}[ranking],
                "Reviews": result["flagged"],
                "Reviews/day": result["reviews_per_day"],
                "Review share": result["realized_review_rate"],
                "Fraud dollars": result["fraud_dollar_share"],
                "Fraud cases": result["recall"],
                "Precision": result["precision"],
                "Legit alerts per fraud": (1 - result["precision"]) / result["precision"]
                if result["precision"] else None,
                "Modeled net savings": result["savings_vs_no_model"],
            })
        return pd.DataFrame(rows)


def load_blind_test_archive(root=ROOT) -> BlindTestArchive | None:
    results_dir = Path(root) / "results"
    results = _json(results_dir / "blind_test_task14.json")
    operating = _json(results_dir / "operating_points_task16.json")
    robustness = _json(results_dir / "robustness_task19.json")
    if not all((results, operating, robustness)):
        return None
    if (results.get("policy_commit") != operating.get("policy_commit")
            or results.get("policy_commit") != robustness.get("policy_commit")
            or results.get("test_rows") != operating.get("test_rows")):
        return None
    return BlindTestArchive(results, operating, robustness)
