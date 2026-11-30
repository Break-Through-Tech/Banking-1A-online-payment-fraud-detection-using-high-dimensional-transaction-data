"""
CatBoost hyperparameter tuning with Optuna (Oct Task #11, Nov Task #8, issue #48).

Starts from the CatBoost baseline (Sept Task #20, validation AUPRC 0.626) and
searches tree depth, regularization, split randomness, row sampling and the
class weight. Follows the same plan as the XGBoost sweep (Oct Task #8):

1. Tune on a random sample of training rows (default 150,000) and score every
   trial on the full frozen validation split (85,044 rows). Each trial
   early-stops on validation AUPRC. The learning rate is fixed at 0.1.
2. Trial 0 is the baseline's own settings, so tuning has to beat it.
3. Refit the best configuration on all 420,066 training rows with several
   seeds (in a fresh process, to keep memory down), log each refit to the
   results registry and save its validation scores in the shared format
   (fraud.scores).

The study is stored in SQLite, so an interrupted sweep resumes where it
stopped (rerun the same command). The blind test split is never used.

Usage
-----
    python -m fraud.models.catboost_tuning --trials 30
    python -m fraud.models.catboost_tuning --trials 0 --refit-seeds 42,43,44   # refit only
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score

from fraud.config import DATA_DIR, REPO_ROOT
from fraud.models import catboost_baseline as cb
from fraud.scores import save_scores

STUDY_NAME = "catboost_task11"
LEARNING_RATE = 0.1      # same as the baseline, fixed during the search
MAX_ITERATIONS = 1500    # per trial
EARLY_STOP = 100         # per trial
REFIT_ITERATIONS = 3000  # same as the baseline
REFIT_EARLY_STOP = 200   # same as the baseline
BASELINE_TRIAL = {"depth": 6, "l2_leaf_reg": 3.0, "random_strength": 1.0, "subsample": 0.8, "spw_power": 1.0}


def load_splits(data_path=None):
    """Train and validation rows, checked against the frozen split sizes."""
    df = pd.read_parquet(data_path or cb.DATA)
    split, sid = cb.assign_split(df)
    sizes = {k: int(v) for k, v in split.value_counts().items()}
    if data_path is None:
        for name, n in cb.EXPECTED_SIZES.items():
            if sizes.get(name) != n:
                raise SystemExit(f"ERROR: {name} has {sizes.get(name)} rows, expected {n}. Stop and check the split.")
    train, valid = df[split == "train"], df[split == "valid"]
    del df
    gc.collect()
    return train, valid, sid, sizes


def matrices(train, valid):
    """CatBoost-ready features: same columns and categorical handling as the baseline."""
    X_tr, X_va = train.drop(columns=cb.DROP), valid.drop(columns=cb.DROP)
    cat_cols = cb.categorical_columns(X_tr)
    return cb.prepare(X_tr, cat_cols), cb.prepare(X_va, cat_cols), cat_cols


def suggest_params(trial: optuna.Trial, base_spw: float) -> dict:
    spw_power = trial.suggest_float("spw_power", 0.3, 1.0)  # 1 = the full class ratio, as in the baseline
    return {
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.01, 10.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "scale_pos_weight": float(base_spw ** spw_power),
    }


def best_params(study: optuna.Study, base_spw: float) -> dict:
    p = dict(study.best_params)
    return {**{k: v for k, v in p.items() if k != "spw_power"},
            "scale_pos_weight": float(base_spw ** p["spw_power"])}


def classifier(params, iterations, early_stop, seed, threads, train_dir=None):
    return CatBoostClassifier(
        iterations=iterations,
        learning_rate=LEARNING_RATE,
        loss_function="Logloss",
        eval_metric="PRAUC:use_weights=false",
        od_type="Iter",
        od_wait=early_stop,
        use_best_model=True,
        random_seed=seed,
        thread_count=threads,
        verbose=0,
        allow_writing_files=train_dir is not None,
        train_dir=str(train_dir) if train_dir else None,
        **params,
    )


def objective_factory(tr_pool, va_pool, y_va, base_spw, threads):
    def objective(trial):
        params = suggest_params(trial, base_spw)
        start = time.time()
        model = classifier(params, MAX_ITERATIONS, EARLY_STOP, seed=42, threads=threads)
        model.fit(tr_pool, eval_set=va_pool)
        score = float(average_precision_score(y_va, model.predict_proba(va_pool)[:, 1]))
        trial.set_user_attr("best_iteration", int(model.get_best_iteration()))
        trial.set_user_attr("seconds", round(time.time() - start, 1))
        trial.set_user_attr("scale_pos_weight", params["scale_pos_weight"])
        return score
    return objective


def log_run(record, registry):
    registry = Path(registry or REPO_ROOT / "results" / "registry.jsonl")
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("a") as fh:
        fh.write(json.dumps(record, default=float) + "\n")


def refit(params, seeds, data_path=None, registry=None, report_dir=None, threads=-1,
          iterations=REFIT_ITERATIONS, notes=""):
    """Train the tuned configuration on the full train split, once per seed."""
    train, valid, sid, sizes = load_splits(data_path)
    X_tr, X_va, cat_cols = matrices(train, valid)
    y_tr, y_va = train["isFraud"].to_numpy(), valid["isFraud"].to_numpy()
    tr_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
    va_pool = Pool(X_va, y_va, cat_features=cat_cols)
    report_dir = Path(report_dir or REPO_ROOT / "reports" / "catboost_tuned")
    report_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in seeds:
        start = time.time()
        model = classifier(params, iterations, REFIT_EARLY_STOP, seed, threads, train_dir=report_dir / "catboost_info")
        model.fit(tr_pool, eval_set=va_pool)
        secs = time.time() - start
        score = model.predict_proba(va_pool)[:, 1]
        metrics = cb.shared_metrics(y_va, score, valid["TransactionAmt"].to_numpy())
        save_scores(valid["TransactionID"].to_numpy(), score, report_dir / f"valid_scores_seed{seed}.parquet")
        if seed == seeds[0]:
            model.save_model(str(report_dir / f"catboost_tuned_seed{seed}.cbm"))
        record = {
            "model": "catboost",
            "task": "Oct #11 tuned (Nov Task 8)",
            "feature_set": "native_raw_all_v1",
            "split_id": sid,
            "split_sizes": sizes,
            "n_features": int(X_tr.shape[1]),
            "n_categorical": len(cat_cols),
            "imbalance": f"scale_pos_weight={params['scale_pos_weight']:.2f} (tuned)",
            "seed": seed,
            "params": {**params, "iterations": iterations, "learning_rate": LEARNING_RATE,
                       "early_stopping_rounds": REFIT_EARLY_STOP},
            "best_iteration": int(model.get_best_iteration()),
            "train_seconds": round(secs, 1),
            "metrics": {"valid": metrics},
            "git_commit": cb.git_commit(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "notes": notes,
        }
        log_run(record, registry)
        records.append(record)
        print(f"seed {seed}: AUPRC {metrics['auprc']:.4f}, best iteration {record['best_iteration']}, "
              f"{secs / 60:.1f} min", flush=True)
        del model
        gc.collect()
    return records


def baseline_auprc():
    path = REPO_ROOT / "results" / "catboost_task20.json"
    if path.exists():
        return float(json.loads(path.read_text())["metrics"]["valid"]["auprc"])
    return None


def earlier_refits(registry, skip_seeds):
    """Tuned refits logged by earlier runs, for seeds not refit in this run (latest record per seed)."""
    registry = Path(registry or REPO_ROOT / "results" / "registry.jsonl")
    if not registry.exists():
        return []
    by_seed = {}
    for line in registry.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("task") == "Oct #11 tuned (Nov Task 8)" and rec.get("seed") not in skip_seeds:
            by_seed[rec["seed"]] = rec
    return [by_seed[s] for s in sorted(by_seed)]


def summarize(study, info, refits):
    trials = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs"))
    done = trials[trials["state"] == "COMPLETE"]
    v = [r["metrics"]["valid"] for r in refits]
    mean = lambda k: float(np.mean([m[k] for m in v])) if v else None
    std = lambda k: float(np.std([m[k] for m in v], ddof=1)) if len(v) > 1 else None
    return {
        "model": "catboost",
        "task": "Oct Task #11 hyperparameter tuning (Nov Task #8, issue #48)",
        "search_method": "Optuna TPE, baseline settings as trial 0",
        "feature_set": "native_raw_all_v1",
        **info,
        "trials_total": int(len(trials)),
        "trials_complete": int(len(done)),
        "tuning_learning_rate": LEARNING_RATE,
        "best_trial": int(study.best_trial.number),
        "best_trial_valid_auprc_on_sample": float(study.best_value),
        "best_params": best_params(study, info["base_spw"]),
        "baseline_auprc_full_train": baseline_auprc(),
        "refit_seeds": [r["seed"] for r in refits],
        "refit_valid": {k: {"mean": mean(k), "std": std(k)} for k in
                        ("auprc", "roc_auc", "recall_at_1pct_review", "recall_at_5pct_review", "ks")} if v else None,
        "refit_best_iterations": [int(r["best_iteration"]) for r in refits],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _refit_command(argv):
    """Same arguments, but --trials 0 (refit only)."""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a == "--trials":
            skip = True
            continue
        if a.startswith("--trials="):
            continue
        out.append(a)
    return [sys.executable, "-m", "fraud.models.catboost_tuning", "--trials", "0", *out]


def main(argv=None):
    p = argparse.ArgumentParser(description="Optuna sweep for CatBoost (Oct Task #11, Nov Task #8)")
    p.add_argument("--data", type=Path, help="default: the canonical Parquet file")
    p.add_argument("--trials", type=int, default=30, help="new trials to run this call (0 = refit only)")
    p.add_argument("--timeout-minutes", type=float, help="stop starting new trials after this long")
    p.add_argument("--sample-rows", type=int, default=150_000)
    p.add_argument("--seed", type=int, default=42, help="seed for the training sample and the sampler")
    p.add_argument("--storage", default=f"sqlite:///{(DATA_DIR / 'optuna_catboost.db').resolve()}")
    p.add_argument("--refit-seeds", default="42,43,44")
    p.add_argument("--skip-refit", action="store_true", help="tune only, no full-data refit")
    p.add_argument("--refit-iterations", type=int, default=REFIT_ITERATIONS)
    p.add_argument("--threads", type=int, default=-1, help="-1 uses every CPU core")
    p.add_argument("--registry", type=Path, help="default: results/registry.jsonl")
    p.add_argument("--report-dir", type=Path, help="default: reports/catboost_tuned")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "catboost_optuna_task11.json")
    p.add_argument("--in-process-refit", action="store_true", help="refit in this process (small data / tests)")
    args = p.parse_args(argv)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(study_name=STUDY_NAME, storage=args.storage, load_if_exists=True,
                                direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=8))

    if args.trials:
        train, valid, sid, sizes = load_splits(args.data)
        if args.sample_rows and args.sample_rows < len(train):
            train = train.sample(n=args.sample_rows, random_state=args.seed)
        X_tr, X_va, cat_cols = matrices(train, valid)
        y_tr, y_va = train["isFraud"].to_numpy(), valid["isFraud"].to_numpy()
        info = {"split_id": sid, "split_sizes": sizes, "n_features": int(X_tr.shape[1]),
                "n_categorical": len(cat_cols), "tuning_rows": int(len(train)),
                "base_spw": float((y_tr == 0).sum() / (y_tr == 1).sum())}
        print(json.dumps(info, indent=2), flush=True)
        study.set_user_attr("info", info)
        tr_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
        va_pool = Pool(X_va, y_va, cat_features=cat_cols)
        del train, valid, X_tr, X_va
        gc.collect()
        if not study.trials:
            study.enqueue_trial(BASELINE_TRIAL)

        def log_trial(study, trial):
            print(f"trial {trial.number:3d} {trial.state.name:8s} AUPRC={trial.value} "
                  f"best={study.best_value:.4f} ({trial.user_attrs.get('seconds', '-')}s, "
                  f"best iteration {trial.user_attrs.get('best_iteration', '-')})", flush=True)

        timeout = args.timeout_minutes * 60 if args.timeout_minutes else None
        study.optimize(objective_factory(tr_pool, va_pool, y_va, info["base_spw"], args.threads),
                       n_trials=args.trials, timeout=timeout, callbacks=[log_trial], gc_after_trial=True)
        del tr_pool, va_pool
        gc.collect()
    else:
        info = study.user_attrs.get("info")
        if info is None or not study.trials:
            raise SystemExit("ERROR: no finished trials in this study yet. Run with --trials first.")

    params = best_params(study, info["base_spw"])
    print(f"best trial {study.best_trial.number}: AUPRC {study.best_value:.4f} on the tuning sample")
    print("best params:", json.dumps(params, indent=2), flush=True)
    seeds = [] if args.skip_refit else [int(s) for s in args.refit_seeds.split(",") if s]
    if args.trials and seeds and not args.in_process_refit:
        # Refit in a fresh process so the tuning data is not held in memory
        # during the full-data fits (the XGBoost refit ran out of memory otherwise).
        cmd = _refit_command(argv if argv is not None else sys.argv[1:])
        print("refitting in a new process:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        return
    refits = refit(params, seeds, args.data, args.registry, args.report_dir, args.threads, args.refit_iterations,
                   notes=f"Oct #11 Optuna best trial {study.best_trial.number}; lr {LEARNING_RATE}") if seeds else []
    refits = earlier_refits(args.registry, set(seeds)) + refits
    summary = summarize(study, info, refits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    trials_csv = args.out.with_name(args.out.stem + "_trials.csv")
    study.trials_dataframe(attrs=("number", "value", "state", "duration", "params", "user_attrs")).to_csv(
        trials_csv, index=False)
    print(f"wrote {args.out} and {trials_csv}")


if __name__ == "__main__":
    main()
