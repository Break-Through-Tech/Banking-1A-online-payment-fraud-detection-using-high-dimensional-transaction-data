"""Verify and explain the frozen seed-42 XGBoost model on validation only."""

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import xgboost as xgb

from fraud import explain, plots
from fraud.models import xgboost_baseline as baseline


MODEL_SHA256 = "580e2a20fbf0f79e0ff2cabc3d8aeaa7f67d4058f1015c4fddb949659a6c73a8"
PREPROCESSING_REFERENCE = "48d7595"
PREPROCESSING_FUNCTIONS = ("add_features_v2", "prepare_features")
REFACTORED_HELPERS = ("fit_frequency_maps", "apply_features_v2", "category_levels", "apply_category_levels")
PREPROCESSING_CONSTANTS = ("ID_COL", "TARGET", "TIME_COL", "AMOUNT_COL", "SECONDS_PER_DAY", "FREQ_COLS", "D_NORMALIZE")
VERIFIED_PREPROCESSORS = {
    # Fingerprints cover the actual callbacks, their local helpers, and the constants they use.
    PREPROCESSING_FUNCTIONS: {
        "bf186f7439119bd15627972e6870454cee5cf544016b87e73e46c3f9dea9dceb":
            "Original 48d7595 preprocessing and Task #10 have identical functions and dependencies.",
    },
    PREPROCESSING_FUNCTIONS + REFACTORED_HELPERS: {
        "8ec6c85244f74d6be10b807e9ec4ad09d97921aaa37b0c37be67e5c5f9e0ccae":
            "PR #88 (5389aae): exact synthetic frame and schema comparison with 48d7595; "
            "frozen-score parity independently reported by Leo.",
    },
}
SPLIT_BLOBS = {
    "train_ids.csv": "8e13d8ce713ec09e8e7b64e8e505bfabfc9c37ee",
    "valid_ids.csv": "ddeaf51c6e833c6ca23bacd7f7cbcdff8f29428b",
}
ITERATION_RANGE = (0, 1641)
TRAIN_ROWS, VALID_ROWS = 420_066, 85_044
SAMPLE_SEED = 42
PARITY_ATOL = 1e-6
ADDITIVITY_ATOL = 1e-4


def verify_booster(path):
    with path.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    if checksum != MODEL_SHA256:
        raise ValueError(f"Frozen booster SHA256 mismatch: {checksum}")
    booster = xgb.Booster()
    booster.load_model(path)
    if (booster.num_features(), booster.feature_types.count("c"),
            booster.num_boosted_rounds(), explain.prediction_iteration_range(booster)) != (
                445, 31, 1741, ITERATION_RANGE):
        raise ValueError("Booster schema or iteration range differs from the issue #71 freeze")
    return booster, {
        "model_sha256": checksum, "seed": 42, "seed_provenance": "issue #71, matched by SHA256",
        "feature_set": "fe_v2", "features": 445, "categorical_features": 31,
        "stored_boosting_rounds": 1741, "best_iteration": 1640,
        "iteration_range": ITERATION_RANGE, "xgboost_version": xgb.__version__,
    }


def git_blob(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def preprocessing_fingerprint(module, functions):
    payload = {
        "functions": {name: inspect.getsource(getattr(module, name)) for name in functions},
        "constants": {name: getattr(module, name) for name in PREPROCESSING_CONSTANTS},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def verify_preprocessing(module=baseline):
    """Accept only reviewed fe_v2 algorithms and report the actual source revision."""
    if module.np is np and module.pd is pd:
        for functions, fingerprints in VERIFIED_PREPROCESSORS.items():
            if all(hasattr(module, name) for name in functions):
                fingerprint = preprocessing_fingerprint(module, functions)
                if fingerprint in fingerprints:
                    return {
                        "reference_commit": PREPROCESSING_REFERENCE,
                        "source_blob": git_blob(Path(module.__file__)),
                        "algorithm_sha256": fingerprint,
                        "compatibility_evidence": fingerprints[fingerprint],
                        "numpy_version": np.__version__,
                        "pandas_version": pd.__version__,
                    }
    raise ValueError("Unverified fe_v2 preprocessing implementation for the frozen booster")


def read_ids(path):
    ids = pd.Index(pd.read_csv(path, usecols=[baseline.ID_COL])[baseline.ID_COL])
    if ids.hasnans or not ids.is_unique:
        raise ValueError(f"Null or duplicate IDs in {path.name}")
    return ids


def read_cohorts(path, split_dir, expected_sizes=(TRAIN_ROWS, VALID_ROWS)):
    train_ids = read_ids(split_dir / "train_ids.csv")
    valid_ids = read_ids(split_dir / "valid_ids.csv")
    if (len(train_ids), len(valid_ids)) != expected_sizes or len(train_ids.intersection(valid_ids)):
        raise ValueError("Unexpected train/validation sizes or overlapping IDs")
    allowed = train_ids.append(valid_ids)
    rows = pd.read_parquet(path, engine="pyarrow", filters=[(baseline.ID_COL, "in", allowed.tolist())])
    ids = pd.Index(rows[baseline.ID_COL])
    if not ids.is_unique or len(ids) != len(allowed) or not ids.isin(allowed).all():
        raise ValueError("Parquet rows do not exactly match the train/validation allowlist")
    # The frozen refit traversed the canonical Parquet in ascending ID order.
    rows.sort_values(baseline.ID_COL, inplace=True)
    return rows[rows[baseline.ID_COL].isin(train_ids)].copy(), rows[rows[baseline.ID_COL].isin(valid_ids)].copy()


def prepare_validation(train, valid):
    train, others = baseline.add_features_v2(train, [valid])
    _, matrices, _, _ = baseline.prepare_features(
        train, others, [baseline.TARGET, baseline.ID_COL, baseline.TIME_COL, "day", "split"],
    )
    return matrices[0]


def validate_schema(booster, features):
    if list(features.columns) != booster.feature_names:
        raise ValueError("Prepared feature names or order differ from the frozen booster")
    category_mask = [isinstance(dtype, pd.CategoricalDtype) for dtype in features.dtypes]
    if category_mask != [kind == "c" for kind in booster.feature_types]:
        raise ValueError("Prepared categorical feature types differ from the frozen booster")


def reference_scores(path, ids, *, npy_id_order=False):
    if path.suffix == ".npy":
        if not npy_id_order or not ids.is_monotonic_increasing:
            raise ValueError("The original .npy requires documented ascending TransactionID order")
        scores = np.load(path, allow_pickle=False)
    elif path.suffix == ".parquet":
        archive = pd.read_parquet(path, engine="pyarrow", columns=[baseline.ID_COL, "score"],
                                  filters=[(baseline.ID_COL, "in", ids.tolist())])
        by_id = archive.set_index(baseline.ID_COL)["score"]
        if not by_id.index.is_unique or len(by_id) != len(ids) or not ids.isin(by_id.index).all():
            raise ValueError("Archive does not contain one score for each validation ID")
        scores = by_id.reindex(ids).to_numpy()
    else:
        raise ValueError("Reference scores must be a validation Parquet or the original .npy")
    if scores.shape != (len(ids),) or not np.isfinite(scores).all():
        raise ValueError("Invalid archived validation score vector")
    return scores


def explain_cohort(booster, features, positions, batch_size, iteration_range):
    # Slice once so every exact TreeSHAP batch uses the same scoring trees.
    scoring_booster = booster[slice(*iteration_range)]
    totals = np.zeros(features.shape[1], dtype=np.float64)
    max_error = 0.0
    examples = []
    for start in range(0, len(positions), batch_size):
        batch = features.iloc[positions[start:start + batch_size]]
        shap = explain.shap_values(scoring_booster, batch, batch=batch_size,
                                   iteration_range=(0, scoring_booster.num_boosted_rounds()))
        margin = booster.predict(xgb.DMatrix(batch, enable_categorical=True),
                                 iteration_range=iteration_range, output_margin=True)
        values = shap.to_numpy(dtype=np.float64)
        errors = np.abs(values.sum(axis=1) - margin)
        if not np.isfinite(errors).all() or (errors > ADDITIVITY_ATOL).any():
            raise ValueError(f"SHAP raw-margin additivity failed: {errors.max()}")
        max_error = max(max_error, float(errors.max()))
        totals += np.abs(values[:, :-1]).sum(axis=0)
        if len(examples) < 3:
            examples.extend(explain.reason_codes(shap.head(3 - len(examples))))
    # The aggregate absolute means can be passed as one nonnegative row to the helper.
    means = pd.DataFrame([np.append(totals / len(positions), 0.0)], columns=[*features.columns, "bias"])
    importance = explain.global_importance(means)
    return importance, explain.family_importance(importance), examples, max_error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Canonical-schema Parquet with train and validation rows")
    parser.add_argument("--reference", type=Path, help="Archived seed-42 validation scores")
    parser.add_argument("--npy-id-order", action="store_true", help="Confirm the original Nov 3 .npy ordering")
    parser.add_argument("--splits", type=Path, default=Path("splits"))
    parser.add_argument("--out", type=Path, help="New directory for verified aggregate outputs")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sample-size", type=int, default=0, help="0 explains all validation rows")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.sample_size < 0:
        parser.error("Batch size must be positive and sample size nonnegative")
    if (args.data or args.reference or args.out) and not all((args.data, args.reference, args.out)):
        parser.error("Provide --data, --reference and --out together, or only --model to verify the booster")
    booster, summary = verify_booster(args.model)
    if args.out is None:
        print(json.dumps(summary, indent=2, allow_nan=False))
        return
    if args.out.exists():
        parser.error("--out must be a new directory")
    preprocessing = verify_preprocessing()
    for filename, expected_blob in SPLIT_BLOBS.items():
        if git_blob(args.splits / filename) != expected_blob:
            raise ValueError(f"{filename} differs from the pinned frozen manifest")

    train, valid = read_cohorts(args.data, args.splits)
    ids = pd.Index(valid[baseline.ID_COL])
    archived = reference_scores(args.reference, ids, npy_id_order=args.npy_id_order)
    labels = valid[baseline.TARGET].to_numpy()
    if not np.isin(labels, [0, 1]).all() or len(np.unique(labels)) != 2:
        raise ValueError("Expected binary labels for both classes on validation")
    features = prepare_validation(train, valid)
    del train, valid
    validate_schema(booster, features)
    scores = np.concatenate([
        booster.predict(xgb.DMatrix(features.iloc[i:i + args.batch_size], enable_categorical=True),
                        iteration_range=ITERATION_RANGE)
        for i in range(0, len(features), args.batch_size)
    ])
    delta = float(np.abs(scores.astype(np.float64) - archived).max())
    auprc = float(average_precision_score(labels, scores))
    print(f"Validation rows: {len(ids)}, max score difference: {delta:.9g}, AUPRC: {auprc:.9f}", flush=True)
    if not math.isfinite(delta) or delta > PARITY_ATOL:
        raise ValueError("Prediction parity failed")

    n = len(features) if args.sample_size == 0 else min(args.sample_size, len(features))
    positions = np.arange(n) if n == len(features) else np.sort(
        np.random.default_rng(SAMPLE_SEED).choice(len(features), size=n, replace=False)
    )
    importance, families, examples, additivity = explain_cohort(
        booster, features, positions, args.batch_size, ITERATION_RANGE,
    )
    summary.update({
        "cohort": "frozen validation, days 122–151", "validation_rows": len(ids),
        "preprocessing": preprocessing, "training_rows": TRAIN_ROWS,
        "reference_alignment": "ascending TransactionID" if args.reference.suffix == ".npy" else "TransactionID join",
        "prediction_max_absolute_difference": delta, "prediction_absolute_tolerance": PARITY_ATOL,
        "validation_auprc": auprc, "shap_rows": n, "shap_method": "exact TreeSHAP",
        "shap_sampling": "full cohort" if n == len(features) else "uniform without replacement",
        "shap_sample_seed": None if n == len(features) else SAMPLE_SEED,
        "shap_max_absolute_margin_error": additivity, "shap_absolute_tolerance": ADDITIVITY_ATOL,
        "shap_batch_size": args.batch_size,
    })
    args.out.mkdir(parents=True)
    importance.to_csv(args.out / "shap_global_importance.csv", index_label="feature")
    families.to_csv(args.out / "shap_family_importance.csv", index_label="family")
    label = f"Final tuned XGBoost (seed 42) | validation {'sample, ' if n < len(features) else ''}n={n:,}"
    for level, table, top_n in (("feature", importance, 15), ("family", families, None)):
        fig = plots.plot_shap_importance(table, level=level, model_label=label, top_n=top_n)
        fig.savefig(args.out / f"shap_{level}_importance.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    for filename, content in (
        ("reason_examples.json", [{"reasons": row} for row in examples]),
        ("verification_summary.json", summary),
    ):
        (args.out / filename).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
