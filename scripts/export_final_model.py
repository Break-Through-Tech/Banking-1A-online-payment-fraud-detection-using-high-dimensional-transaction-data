"""Build a local serving bundle from the frozen model and train/validation splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from fraud import thresholds
from fraud.config import PARQUET_PATH, REPO_ROOT
from fraud.predict import (
    CostConfig,
    OperatingPolicy,
    PlattCalibration,
    fit_xgboost_preprocessor,
    save_xgboost_artifact,
)
from fraud.split import load_split, split_id

POLICY_FILE = REPO_ROOT / "results/operating_policy_task16.json"
POLICY_SHA256 = "d4b22e7ecb8689c5c40c19689debe759f730d07044799e88c2a7674796ba007b"
TRAIN_ROWS = 420_066
VALIDATION_ROWS = 85_044


def read_split(dataset: Path, name: str, expected_rows: int) -> pd.DataFrame:
    ids = load_split(name)
    rows = pd.read_parquet(dataset, engine="pyarrow", filters=[("TransactionID", "in", ids.tolist())])
    actual = rows["TransactionID"]
    if len(ids) != expected_rows or len(actual) != len(ids) or not actual.is_unique or not actual.isin(ids).all():
        raise ValueError(f"Dataset rows differ from the frozen {name} allowlist.")
    return rows


def verify_validation(scores: np.ndarray, validation: pd.DataFrame, policy: dict, saved: Path | None) -> str:
    labels = validation["isFraud"].to_numpy(dtype=int)
    amounts = validation["TransactionAmt"].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("The frozen booster produced nonfinite validation scores.")
    cal = policy["calibration"]
    probability = thresholds.apply_platt(scores, cal["slope"], cal["intercept"])
    archived = pd.DataFrame(cal["validation_deciles"]).set_index("bin")
    pd.testing.assert_frame_equal(thresholds.calibration_table(labels, probability),
                                  archived, check_dtype=False, rtol=0, atol=2e-7)

    # Use the archived queue size to check the cutoff position. A last-place
    # value can round across the cutoff on a different CPU or XGBoost build.
    for entry in policy["policies"]:
        ranking = (thresholds.expected_loss(probability, amounts, policy["costs"]["chargeback_fee"])
                   if entry["serving_ranking"] == "expected_loss" else probability)
        expected = entry["validation"]
        selected = np.argsort(-ranking, kind="stable")[:expected["flagged"]]
        np.testing.assert_allclose(ranking[selected[-1]], entry["threshold"], rtol=2e-6, atol=1e-7)
        np.testing.assert_equal(labels[selected].sum(), expected["fraud_caught"])
        np.testing.assert_allclose((amounts[selected] * labels[selected]).sum(),
                                   expected["fraud_dollars_caught"], rtol=0, atol=0.005)

    if saved is None:
        return "matched committed calibration deciles and all four validation operating points"
    reference = np.load(saved, allow_pickle=False)
    np.testing.assert_array_equal(scores, reference)
    return "matched all saved raw validation scores exactly and reproduced archived checks"


def export(model: Path, dataset: Path, output: Path, validation_scores: Path | None) -> str:
    if output.exists():
        raise FileExistsError(f"Bundle directory already exists: {output}")
    policy_text = POLICY_FILE.read_text(encoding="utf-8")
    if hashlib.sha256(policy_text.encode()).hexdigest() != POLICY_SHA256:
        raise ValueError("The checked-in frozen policy has changed.")
    policy = json.loads(policy_text)
    frozen_model = policy["model"]
    if hashlib.sha256(model.read_bytes()).hexdigest().upper() != frozen_model["sha256"]:
        raise ValueError("Booster SHA-256 does not match the freeze record.")
    frozen_split = split_id()
    if frozen_split != policy["split_id"]:
        raise ValueError("The split ID lists do not match the frozen policy.")

    booster = xgb.Booster()
    booster.load_model(model)
    rounds = tuple(frozen_model["iteration_range"])
    train = read_split(dataset, "train", TRAIN_ROWS)
    preprocessor = fit_xgboost_preprocessor(train, feature_set=frozen_model["feature_set"])
    del train
    valid = read_split(dataset, "valid", VALIDATION_ROWS).sort_values("TransactionID")
    matrix = xgb.DMatrix(preprocessor.transform(valid), enable_categorical=True)
    scores = booster.predict(matrix, iteration_range=rounds)
    checks = verify_validation(scores, valid, policy, validation_scores)
    del valid, matrix

    calibration = policy["calibration"]
    costs = policy["costs"]
    primary = policy["primary_policy"]
    cutoff = next(entry for entry in policy["policies"] if all(entry[key] == val for key, val in primary.items()))
    save_xgboost_artifact(
        output, booster, preprocessor, model_id="banking-1a-frozen-xgboost-seed42",
        split_id=frozen_split, iteration_range=rounds,
        calibration=PlattCalibration(calibration["slope"], calibration["intercept"]),
        costs=CostConfig(costs["chargeback_fee"], costs["review_cost"]),
        policy=OperatingPolicy("provisional", cutoff["serving_ranking"], cutoff["threshold"]),
        metadata={"source_booster_sha256": frozen_model["sha256"], "source_policy_sha256": POLICY_SHA256,
                  "validation_rows": VALIDATION_ROWS, "validation_check": checks},
    )
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Original xgboost_tuned.json from the team Drive")
    parser.add_argument("--dataset", type=Path, default=PARQUET_PATH, help="Original merged training Parquet")
    parser.add_argument("--out", type=Path, default=Path("models/serving/frozen-xgboost"))
    parser.add_argument("--validation-scores", type=Path, help="Optional original valid_scores.npy for exact parity")
    args = parser.parse_args()
    checks = export(args.model, args.dataset, args.out, args.validation_scores)
    print(f"Validation check: {checks}")
    print(f"Serving bundle: {args.out}")


if __name__ == "__main__":
    main()
