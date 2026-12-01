from pathlib import Path
import gc

import numpy as np
import pandas as pd
import xgboost as xgb

from fraud.models.xgboost_baseline import (
    load_merged,
    assign_split,
    add_features_v2,
    prepare_features,
    TARGET,
    ID_COL,
    TIME_COL,
    AMOUNT_COL,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "task19_xgboost.json"
OUTPUT_PATH = ROOT / "reports" / "blind_test_predictions.csv"

def main():
    print("Loading dataset...")
    df = load_merged()

    print("Applying frozen split...")
    split = assign_split(df)
    print("Split source:", split.attrs.get("source"))

    train = df[split == "train"].copy()
    test = df[split == "test"].copy()

    print("Train rows:", len(train))
    print("Test rows:", len(test))

    print("Applying fe_v2 features...")
    train, others = add_features_v2(train, [test])
    test = others[0]

    drop = [TARGET, ID_COL, TIME_COL, "day", "split"]

    print("Preparing categorical features...")
    X_train, others, feature_cols, cat_cols = prepare_features(
        train, [test], drop
    )
    X_test = others[0]

    del X_train, others, train
    gc.collect()

    print("Loading saved XGBoost model...")
    model = xgb.Booster()
    model.load_model(str(MODEL_PATH))

    print("Creating test DMatrix...")
    dtest = xgb.DMatrix(
        X_test,
        label=test[TARGET].values,
        enable_categorical=True,
    )

    print("Generating predictions...")
    try:
        best_iteration = model.best_iteration
        predictions = model.predict(
            dtest,
            iteration_range=(0, best_iteration + 1),
        )
    except Exception:
        predictions = model.predict(dtest)

    output_columns = [
        TARGET,
        "ProductCD",
        "card4",
        "card6",
        "DeviceType",
        "has_identity",
        AMOUNT_COL,
    ]

    result = test[output_columns].copy()
    result["prediction"] = predictions

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("\nSUCCESS!")
    print("Predictions saved to:", OUTPUT_PATH)
    print("Rows:", len(result))
    print("Columns:", result.columns.tolist())
    print("\nFirst five rows:")
    print(result.head())

if __name__ == "__main__":
    main()
PY 
