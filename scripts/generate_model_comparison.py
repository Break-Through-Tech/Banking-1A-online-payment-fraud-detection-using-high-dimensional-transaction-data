"""Build presentation figures from archived validation results and optional score exports."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from fraud.evaluation import evaluate
from fraud.plots import plot_confusion_matrix, plot_precision_recall

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("docs/figures/november/model_comparison")
HISTORY_FILE = "results/xgboost_history_nov_task10.json"
HISTORY_REV = "55127b504e789ca502497c5700502be4ba458b92"
HISTORY_BRANCH = "orator/nov-task10-history-features"
FULL = "Full validation"
JUDGE = "Ensemble judge half"
METRICS = ("auprc", "roc_auc", "recall_at_1pct_review", "recall_at_5pct_review")
COLORS = {
    "xgb": "#175A8A", "lgbm": "#18836B", "cat": "#92521D", "mlp": "#704D9A",
    "ft": "#905678", "lr": "#56667C", "rf": "#356A80", "ensemble": "#517C50",
}
INK = "#192B40"
GRID = "#DBE4EF"

CONFIGS = {
    "lr": ("Logistic regression", "lr"),
    "rf": ("Random forest", "rf"),
    "cat_baseline": ("CatBoost baseline", "cat"),
    "lgbm_encoded": ("LightGBM explicit encoding", "lgbm"),
    "lgbm_baseline": ("LightGBM baseline", "lgbm"),
    "lgbm_first": ("LightGBM first tuning pass", "lgbm"),
    "lgbm_tuned": ("LightGBM refined tuning", "lgbm"),
    "xgb_raw": ("XGBoost raw baseline", "xgb"),
    "xgb_baseline": ("XGBoost engineered baseline", "xgb"),
    "xgb_tuned": ("XGBoost October tuned", "xgb"),
    "mlp_bce_weighted": ("MLP weighted BCE", "mlp"),
    "mlp_bce_sqrt": ("MLP weighted BCE + dropout", "mlp"),
    "mlp_focal": ("MLP focal loss", "mlp"),
    "ft": ("FT-Transformer", "ft"),
    "xgb_no_history": ("XGBoost no history (November)", "xgb"),
    "xgb_history": ("XGBoost with history (November)", "xgb"),
}
JUDGE_CONFIGS = {
    "xgb": ("XGBoost input", "xgb"),
    "lgbm": ("LightGBM input", "lgbm"),
    "cat": ("CatBoost input", "cat"),
    "rank_average": ("Rank average", "ensemble"),
    "rank_stack": ("Rank stack", "ensemble"),
    "logodds_average": ("Log-odds average", "ensemble"),
    "logodds_stack": ("Log-odds stack", "ensemble"),
}


def read_history(root, override=None):
    """Use the checked-in result, or the archived Task #10 revision without checkout."""
    if override is not None:
        return json.loads(override.read_text(encoding="utf-8")), str(override)
    path = root / HISTORY_FILE
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")), HISTORY_FILE
    result = subprocess.run(
        ["git", "-C", str(root), "show", f"{HISTORY_REV}:{HISTORY_FILE}"],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        return json.loads(result.stdout), f"{HISTORY_REV}:{HISTORY_FILE}"
    return None, None


def flatten_metrics(metrics):
    """Normalize metric aliases while leaving unavailable values absent."""
    fields = ("threshold", "precision", "recall", "f1", "fpr", "ks", *METRICS)
    out = {name: metrics[name] for name in fields if name in metrics and metrics[name] is not None}
    for rate in (1, 5):
        alias = f"recall_at_{rate}pct"
        if alias in metrics:
            out.setdefault(f"{alias}_review", metrics[alias])
    for key, item in metrics.get("dollar_capture", {}).items():
        match = re.fullmatch(r"top_?(\d+)pct", key)
        if match:
            for target, aliases in (
                ("dollar_share", ("fraud_dollar_capture_rate", "fraud_dollar_share")),
                ("dollars", ("fraud_dollars_captured",)),
            ):
                for alias in aliases:
                    if alias in item and item[alias] is not None:
                        out[f"{target}_at_{match[1]}pct"] = item[alias]
                        break
    confusion = metrics.get("confusion", {})
    if all(k in confusion for k in ("tn", "fp", "fn", "tp")):
        out.update({k: confusion[k] for k in ("tn", "fp", "fn", "tp")})
    return out


def run_row(config, record, source, *, cohort=FULL, metrics=None, validation_rows=None):
    if cohort == JUDGE:
        label, family = JUDGE_CONFIGS.get(config, (config, "ensemble"))
    else:
        label, family = CONFIGS[config]
    seed = record.get("seed")
    return {
        "cohort": cohort, "config": config, "label": label, "family": family,
        "split_id": record.get("split_id"), "validation_rows": validation_rows or record.get("split_sizes", {}).get("valid"),
        "feature_set": record.get("feature_set"),
        "statistic": "single seed" if seed is not None else "held-out run",
        "seed": seed, "seed_count": 1 if seed is not None else None, "source": source,
        **flatten_metrics(record["metrics"]["valid"] if metrics is None else metrics),
    }


def summarize_runs(rows):
    """Return one chart row per configuration and compute sample SDs across seeds."""
    groups = {}
    for row in rows:
        groups.setdefault((row["cohort"], row["config"]), []).append(row)
    output = []
    for group in groups.values():
        if len(group) == 1:
            output.append(group[0])
            continue
        first = group[0]
        seeds = {r["seed"] for r in group}
        if None in seeds or len(seeds) != len(group) or any(
            len({r[key] for r in group}) != 1 for key in ("split_id", "validation_rows", "feature_set")
        ):
            raise ValueError(f"Cannot combine non-comparable runs for {first['config']}")
        row = {key: first[key] for key in (
            "cohort", "config", "label", "family", "split_id", "validation_rows", "feature_set"
        )}
        row.update(statistic="seed mean", seed=None, seed_count=len(group),
                   source="; ".join(dict.fromkeys(r["source"] for r in group)))
        common = set.intersection(*(set(r) for r in group))
        for metric in sorted(common):
            if metric in METRICS or metric.startswith(("dollar_share_at_", "dollars_at_")):
                values = [r[metric] for r in group]
                row[metric] = mean(values)
                row[f"{metric}_sd"] = stdev(values)
        output.append(row)
    return output


def collect_runs(root, history=None):
    def read(name):
        return json.loads((root / "results" / name).read_text(encoding="utf-8"))

    rows = []
    sources = (
        ("lr", "linear_rf_task17.json", "logistic_regression"),
        ("rf", "linear_rf_task17.json", "random_forest"),
        ("cat_baseline", "catboost_task20.json", None),
        ("lgbm_baseline", "lightgbm_task18.json", None),
        ("ft", "ft_transformer_task15.json", None),
    )
    for config, filename, key in sources:
        record = read(filename)
        rows.append(run_row(config, record if key is None else record[key],
                            f"results/{filename}" + (f"#{key}" if key else "")))

    tuning = read("lightgbm_optuna_task10.json")
    for config, key in (("lgbm_first", "first_tuned"), ("lgbm_tuned", "refined_tuned")):
        rows.append(run_row(config, tuning, f"results/lightgbm_optuna_task10.json#{key}", metrics=tuning[key]))

    notebook = root / "notebooks/baseline_lightgbm.ipynb"
    for cell_number, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"], 1):
        for output in cell.get("outputs", []):
            raw = "".join(output.get("text", [])).lstrip()
            if raw.startswith("{") and '"Recall@1%"' in raw and "lightgbm_task11_encoded/evaluation_metrics.json" in raw:
                info, _ = json.JSONDecoder().raw_decode(raw)
                rows.append(run_row("lgbm_encoded", {
                    "split_id": "derived:TransactionDT", "feature_set": "task11_encoded_full_v1", "seed": 42,
                }, f"notebooks/{notebook.name}#cell-{cell_number}", metrics={
                    "auprc": info["AUPRC"], "precision": info["Precision"], "recall": info["Recall"],
                    "f1": info["F1"], "fpr": info["FPR"], "ks": info["KS"], "threshold": 0.5,
                    "recall_at_1pct_review": info["Recall@1%"], "recall_at_5pct_review": info["Recall@5%"],
                }, validation_rows=85044))

    for i, line in enumerate((root / "results/registry.jsonl").read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        task = record.get("task")
        if task == "#19 baseline" and record.get("model") == "xgboost":
            config = {"raw_all_v1": "xgb_raw", "fe_v2": "xgb_baseline"}.get(record["feature_set"])
        elif task == "Oct #8 tuned":
            config = "xgb_tuned"
        elif task == "Oct #14 DL baseline":
            config = f"mlp_{record['params']['loss']}"
        else:
            continue
        if config in CONFIGS:
            rows.append(run_row(config, record, f"results/registry.jsonl:{i}"))

    history_record, source = read_history(root, history)
    gate = None
    if history_record is not None:
        lookup = {"fe_v2": "xgb_no_history", "fe_v2_history": "xgb_history"}
        for run in history_record["runs"]:
            rows.append(run_row(lookup[run["feature_set"]], run, f"{source}#runs"))
        gate = history_record["required_auprc_gain_per_seed"]

    ensemble = read("ensemble_task17.json")
    for config, metrics in ensemble["metrics"]["judge_half"].items():
        rows.append(run_row(config, ensemble, f"results/ensemble_task17.json#metrics.judge_half.{config}",
                            cohort=JUDGE, metrics=metrics, validation_rows=ensemble["split_sizes"]["judge"]))

    return rows, gate


def load_scores(path, valid_ids, expected, expected_rows, *, threshold=0.5):
    """Validate a score export against the recorded AP and, when present, frozen IDs."""
    frame = pd.read_csv(path).rename(columns={"isFraud": "y_true", "fraud_score": "y_score"})
    if len(frame) != expected_rows:
        raise ValueError(f"{path.name} does not have the recorded validation row count")
    if "TransactionID" in frame:
        ids = pd.Index(frame["TransactionID"])
        if ids.has_duplicates or len(ids) != len(valid_ids) or not ids.isin(valid_ids).all():
            raise ValueError(f"{path.name} does not match the frozen validation IDs")
    y = frame["y_true"].to_numpy()
    score = frame["y_score"].to_numpy()
    if set(y) != {0, 1} or not np.isfinite(score).all():
        raise ValueError(f"{path.name} needs finite scores and both binary classes")
    amount = frame["TransactionAmt"].to_numpy() if "TransactionAmt" in frame else None
    metrics = evaluate(y, score, amount=amount, threshold=threshold)
    if not np.isclose(metrics["auprc"], expected, atol=5.1e-7, rtol=0):
        raise ValueError(f"{path.name} does not reproduce the recorded validation AUPRC")
    return y, score, metrics, "frozen IDs and AUPRC" if "TransactionID" in frame else "row count and AUPRC only"


def add_score_exports(rows, files, valid_ids):
    curves = []
    for config, path in files.items():
        matches = [r for r in rows if r["cohort"] == FULL and r["config"] == config]
        if len(matches) != 1:
            raise ValueError(f"{config}: score exports currently require one recorded full-validation run")
        row = matches[0]
        y, score, metrics, verification = load_scores(
            path, valid_ids, row["auprc"], row["validation_rows"], threshold=row.get("threshold", 0.5),
        )
        derived = {key: value for key, value in flatten_metrics(metrics).items() if key not in row}
        row["score_derived_metrics"] = "; ".join(sorted(derived))
        for metric, value in derived.items():
            row[metric] = value
        row["score_source"] = path.name
        row["score_verification"] = verification
        curves.append((row, y, score))
    return curves


def operating_points(root):
    source = "results/oct_analysis/operating_points.csv"
    return [{
        "cohort": FULL, "config": f"xgb_oct_{r.strategy}", "label": "October tuned XGBoost",
        "family": "xgb", "statistic": "operating point", "seed": 42, "seed_count": 1,
        "validation_rows": 85044, "split_id": "chrono-v1-c3eab22dc2",
        "ranking": r.strategy, "review_rate": r.review_rate, "threshold": r.threshold,
        "precision": r.precision, "recall": r.recall, "fpr": r.fpr,
        "fraud_dollar_share": r.fraud_dollar_share, "fraud_dollars": r.fraud_dollars_caught,
        "source": source,
    } for r in pd.read_csv(root / source).itertuples(index=False)]



def setup_axes(ax, title, xlabel=None):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def labels(rows):
    result = []
    for row in rows:
        if row["statistic"] == "seed mean":
            suffix = f" ({row['seed_count']} seeds)"
        elif row.get("seed") is not None:
            suffix = f" (seed {row['seed']})"
        else:
            suffix = ""
        result.append(row["label"] + suffix)
    return result


def auprc_bars(ax, rows, title):
    y = np.arange(len(rows))
    values = [r["auprc"] for r in rows]
    ax.barh(y, values, color=[COLORS[r["family"]] for r in rows], height=.62)
    for i, row in enumerate(rows):
        sd = row.get("auprc_sd")
        offset = sd or 0
        if sd is not None:
            ax.errorbar(row["auprc"], i, xerr=sd, color=INK, capsize=3)
        ax.text(row["auprc"] + offset + .012, i, f"{row['auprc']:.3f}", va="center", color=INK)
    ax.set(yticks=y, yticklabels=labels(rows), xlim=(0, max(values) + .11))
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    setup_axes(ax, title, "Validation AUPRC (average precision)")


def recall_bars(ax, rows, title):
    rows = [r for r in rows if any(f"recall_at_{rate}pct_review" in r for rate in (1, 5))]
    positions = np.arange(len(rows))
    for rate, offset, color in ((1, -.16, "#175A8A"), (5, .16, "#18836B")):
        key = f"recall_at_{rate}pct_review"
        kept = [(i, r) for i, r in enumerate(rows) if key in r]
        if kept:
            ax.barh([i + offset for i, _ in kept], [r[key] for _, r in kept],
                    color=color, height=.28, label=f"Top {rate}% reviewed")
        for i, row in kept:
            if f"{key}_sd" in row:
                ax.errorbar(row[key], i + offset, xerr=row[f"{key}_sd"], color=INK, capsize=2, linewidth=1)
    ax.set(yticks=positions, yticklabels=labels(rows), xlim=(0, .84))
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", color=GRID)
    ax.legend(loc="lower right")
    setup_axes(ax, title, "Share of fraud cases captured")


def dollar_heatmap(rows, output, cohort, filename):
    budgets = sorted({
        int(match[1]) for row in rows for key in row
        if (match := re.fullmatch(r"dollar_share_at_(\d+)pct", key))
    })
    rows = [r for r in rows if any(f"dollar_share_at_{rate}pct" in r for rate in budgets)]
    if not rows:
        return
    values = np.array([[r.get(f"dollar_share_at_{rate}pct", np.nan) for rate in budgets] for r in rows])
    fig, ax = plt.subplots(figsize=(11, max(3, .46 * len(rows) + 1.5)), layout="constrained")
    cmap = plt.get_cmap("Blues").with_extremes(bad="#EDF2F7")
    ax.imshow(values, cmap=cmap, aspect="auto", vmin=0, vmax=1)
    for i, row in enumerate(rows):
        for j, rate in enumerate(budgets):
            value = values[i, j]
            sd = row.get(f"dollar_share_at_{rate}pct_sd")
            label = "—" if np.isnan(value) else f"{value:.1%}"
            if sd is not None:
                label += f" ± {sd * 100:.1f} pp"
            ax.text(j, i, label, ha="center", va="center",
                    color="white" if value >= .62 else INK, fontsize=9)
    ax.set(xticks=range(len(budgets)), xticklabels=[f"Top {r}%" for r in budgets],
           yticks=range(len(rows)), yticklabels=labels(rows))
    setup_axes(ax, f"{cohort} | Fraud dollars captured", "Share of transactions reviewed by model score")
    save(fig, output, filename)


def plot_history(rows, gate, output):
    by_seed = {(r["config"], r["seed"]): r["auprc"] for r in rows
               if r["config"] in ("xgb_history", "xgb_no_history")}
    seeds = sorted({seed for _, seed in by_seed})
    baseline = [by_seed["xgb_no_history", seed] for seed in seeds]
    history = [by_seed["xgb_history", seed] for seed in seeds]
    gains = np.array(history) - baseline
    x = np.arange(len(seeds))
    fig, (ax, delta) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    ax.plot(x, baseline, "o-", color=COLORS["xgb"], label="No history")
    ax.plot(x, history, "s-", color="#9B5C27", label="With history")
    ax.set(xticks=x, xticklabels=seeds, ylabel="Validation AUPRC")
    ax.legend()
    setup_axes(ax, "Paired validation results", "Seed")
    delta.bar(x, gains, width=.55, color=["#18836B" if g >= 0 else "#9B5C27" for g in gains])
    delta.axhline(0, color=INK, linewidth=.8)
    delta.axhline(gate, color=INK, linestyle="--", label=f"Required +{gate:.2f}")
    delta.set(xticks=x, xticklabels=seeds, ylabel="AUPRC change")
    delta.legend()
    setup_axes(delta, "Effect of adding transaction history", "Seed")
    save(fig, output, "history_by_seed")


def plot_confusions(rows, output, cohort, filename):
    selected = [r for r in rows if all(k in r for k in ("threshold", "tn", "fp", "fn", "tp"))]
    for offset in range(0, len(selected), 9):
        page = selected[offset:offset + 9]
        fig, axes = plt.subplots((len(page) + 2) // 3, 3, squeeze=False, figsize=(11, 3.25 * ((len(page) + 2) // 3)),
                                 layout="constrained")
        for ax, row in zip(axes.flat, page):
            counts = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=int)
            display = plot_confusion_matrix(counts=counts, ax=ax)
            ax.set_xticklabels(["Legitimate", "Fraud"])
            ax.set_yticklabels(["Legitimate", "Fraud"])
            ax.set_title(f"{labels([row])[0]}\nScore threshold {row['threshold']:g}", fontsize=9, color=INK)
            display.im_.set_clim(0, counts.max())
        for ax in list(axes.flat)[len(page):]:
            ax.set_visible(False)
        fig.suptitle(f"{cohort} | Confusion matrices at recorded thresholds\n"
                     "Cells show transaction counts; score scales vary by model", color=INK, fontsize=15)
        suffix = f"_{offset // 9 + 1}" if len(selected) > 9 else ""
        save(fig, output, filename + suffix)


def generate(root, output, *, history=None, scores_dir=None):
    rows, gate = collect_runs(root, history)
    if gate is None:
        print(
            f"Task #10 results unavailable. Skipping history figures and rows. "
            f"Run git fetch origin {HISTORY_BRANCH} or pass --history PATH.",
            file=sys.stderr,
        )
    files = {} if scores_dir is None else {
        config: scores_dir / f"{config}.csv" for config in CONFIGS
        if (scores_dir / f"{config}.csv").is_file()
    }
    curves = add_score_exports(
        rows, files, pd.read_csv(root / "splits/valid_ids.csv")["TransactionID"]
    ) if files else []
    summary = summarize_runs(rows)
    full = sorted((r for r in summary if r["cohort"] == FULL), key=lambda r: r["auprc"], reverse=True)
    judge = sorted((r for r in summary if r["cohort"] == JUDGE), key=lambda r: r["auprc"], reverse=True)
    operations = operating_points(root)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows + [r for r in summary if r["statistic"] == "seed mean"] + operations).to_csv(
        output / "model_comparison_metrics.csv", index=False
    )

    with plt.rc_context({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK}):
        fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
        auprc_bars(ax, full, "Full validation | Model ranking by AUPRC")
        save(fig, output, "validation_auprc")

        fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), layout="constrained")
        by_config = {r["config"]: r for r in full}
        auprc_bars(axes[0], [by_config[k] for k in ("xgb_baseline", "xgb_tuned")],
                   "XGBoost | Frozen full validation")
        auprc_bars(axes[1], [by_config[k] for k in ("lgbm_baseline", "lgbm_first", "lgbm_tuned")],
                   "LightGBM | Day-derived full validation")
        save(fig, output, "baseline_vs_tuned")

        fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
        recall_bars(ax, full, "Full validation | Recall at fixed review budgets")
        save(fig, output, "validation_review_recall")
        dollar_heatmap(full, output, FULL, "validation_dollar_capture")

        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for name, title, color in (("score", "Calibrated fraud probability", "#175A8A"),
                                   ("expected_loss", "Expected loss", "#18836B")):
            part = sorted((r for r in operations if r["ranking"] == name), key=lambda r: r["review_rate"])
            ax.plot([r["review_rate"] for r in part], [r["fraud_dollar_share"] for r in part],
                    "o-", label=title, color=color)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel("Share of fraud dollars captured")
        ax.set_ylim(0, 1)
        ax.grid(color=GRID)
        ax.legend()
        setup_axes(ax, "October tuned XGBoost | Seed 42, full validation", "Share of transactions reviewed")
        save(fig, output, "october_dollar_capture_by_ranking")

        if gate is not None:
            plot_history(rows, gate, output)
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
        auprc_bars(axes[0], judge, "Ensemble judge half | Validation days 137–151")
        recall_bars(axes[1], judge, "Recall at fixed review budgets | Same judge rows")
        save(fig, output, "ensemble_judge_half")
        dollar_heatmap(judge, output, JUDGE, "ensemble_dollar_capture")
        plot_confusions([r for r in rows if r["cohort"] == FULL], output, FULL, "validation_confusions")
        plot_confusions(judge, output, JUDGE, "ensemble_confusions")

        if curves:
            fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
            curve_colors = ("#175A8A", "#18836B", "#92521D", "#704D9A", "#56667C")
            for i, (row, y, score) in enumerate(curves):
                display = plot_precision_recall(y, score, ax=ax, name=row["label"])
                display.line_.set_color(curve_colors[i % len(curve_colors)])
            ax.legend(loc="lower left")
            ax.set(xlim=(0, 1), ylim=(0, 1.03))
            ax.grid(color=GRID)
            setup_axes(ax, "Full validation | Precision–recall from saved scores", "Recall")
            save(fig, output, "validation_precision_recall")
    return rows, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, help=f"Defaults to {OUTPUT} within --root")
    parser.add_argument("--history", type=Path, help="Override the archived Task #10 result JSON")
    parser.add_argument("--scores-dir", type=Path, help="Folder of optional validation CSVs named by config ID")
    args = parser.parse_args(argv)
    output = args.out or args.root / OUTPUT
    generate(args.root, output, history=args.history,
             scores_dir=args.scores_dir or args.root / "data/model_comparison_scores")
    print(f"Wrote validation comparison outputs to {output}")


if __name__ == "__main__":
    main()
