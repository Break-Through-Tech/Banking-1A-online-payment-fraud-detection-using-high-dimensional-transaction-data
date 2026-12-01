"""Summarize the 3-seed ensemble check (Nov Task 12, issue #70).

Reads the per-seed stack results written by

    python -m fraud.models.stack_ensemble --scores ... --out reports/ensemble/seed<N>.json
    python -m fraud.models.stack_ensemble --scores ... --out reports/ensemble/seed<N>_mlp.json

and writes the decision table (tuned XGBoost against the log-odds stack, per
seed) with both readings of the team's "at least 0.01 AUPRC across 3 seeds"
rule. It reports the evidence and does not pick a winner; the team decides.
All numbers are on validation days 137-151, the half the stack never saw.

    python scripts/summarize_ensemble_seeds.py            # writes results/ensemble_3seed_task12.json
    python scripts/summarize_ensemble_seeds.py --registry # and appends one line to results/registry.jsonl
"""

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44)
BAR = 0.01
METRICS = ("auprc", "roc_auc", "recall_at_1pct_review", "recall_at_5pct_review")
REPORTS = Path("reports/ensemble")


def candidate_metrics(m):
    out = {k: m[k] for k in METRICS}
    out["fraud_dollar_capture_5pct"] = m["dollar_capture"]["top_5pct"]["fraud_dollar_capture_rate"]
    return out


def variant(suffix):
    runs = {s: json.loads((REPORTS / f"seed{s}{suffix}.json").read_text()) for s in SEEDS}
    per_seed, gains = [], []
    for s, r in runs.items():
        judged = r["metrics"]["judge_half"]
        gain = judged["logodds_stack"]["auprc"] - judged["xgb"]["auprc"]
        gains.append(gain)
        per_seed.append({
            "seed": s,
            "inputs": r["inputs"],
            "xgb_auprc": judged["xgb"]["auprc"],
            "logodds_stack_auprc": judged["logodds_stack"]["auprc"],
            "auprc_gain": gain,
            "logodds_stack_weights": r["stack_weights"]["logodds_stack"],
            "best_on_judge_half": r["best_on_judge_half"],
            "candidates": {name: candidate_metrics(m) for name, m in judged.items()},
        })
    first = next(iter(runs.values()))
    return first, {
        "per_seed": per_seed,
        "mean_auprc_gain": float(np.mean(gains)),
        "min_auprc_gain": float(np.min(gains)),
        "sd_auprc_gain": float(np.std(gains, ddof=1)),
        "passes_mean_reading": bool(np.mean(gains) >= BAR),
        "passes_every_seed_reading": bool(np.min(gains) >= BAR),
    }


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main(argv=None):
    p = argparse.ArgumentParser(description="Summarize the 3-seed ensemble check (Nov Task 12)")
    p.add_argument("--out", type=Path, default=Path("results/ensemble_3seed_task12.json"))
    p.add_argument("--registry", action="store_true", help="also append one line to results/registry.jsonl")
    a = p.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"ERROR: {a.out} already exists. Results files are never overwritten.")

    first, trees = variant("")
    variants = {"xgb_lgbm_cat": trees}
    if all((REPORTS / f"seed{s}_mlp.json").exists() for s in SEEDS):
        variants["xgb_lgbm_cat_mlp"] = variant("_mlp")[1]

    record = {
        "model": "ensemble",
        "task": "Nov #12 3-seed ensemble check (issue #70)",
        "feature_set": "model_scores",
        "split_id": first["split_id"],
        "split_sizes": first["split_sizes"],
        "seeds": list(SEEDS),
        "comparison": "log-odds stack vs tuned XGBoost, AUPRC on validation days 137-151",
        "rule": f"stack must beat tuned XGBoost by at least {BAR} AUPRC across 3 seeds",
        "variants": variants,
        "git_commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": "Stack fitted on days 122-136, every candidate judged on days 137-151. "
                 "Evidence only, no winner declared: final model selection is #71.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(record, indent=2, default=float) + "\n")
    print("Saved", a.out)
    for name, v in variants.items():
        print(f"{name}: mean gain {v['mean_auprc_gain']:+.4f}, smallest {v['min_auprc_gain']:+.4f}, "
              f"mean reading {'pass' if v['passes_mean_reading'] else 'fail'}, "
              f"every-seed reading {'pass' if v['passes_every_seed_reading'] else 'fail'}")
    if a.registry:
        with Path("results/registry.jsonl").open("a") as f:
            f.write(json.dumps(record, default=float) + "\n")
        print("Appended to results/registry.jsonl")


if __name__ == "__main__":
    main()
