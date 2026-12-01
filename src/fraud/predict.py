"""Artifact-based, validation-independent transaction scoring."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import numpy as np
import pandas as pd
import xgboost as xgb

from fraud import explain, thresholds
from fraud.models import xgboost_baseline as xb

SCHEMA_VERSION = 1
MODEL_FILE = "model.ubj"
MANIFEST_FILE = "manifest.json"
SERVING_FEATURE_SETS = ("raw_all_v1", "fe_v2")
DROPPED_COLUMNS = {xb.TARGET, xb.ID_COL, xb.TIME_COL, "day", "split"}


class PredictionInputError(ValueError):
    """Input does not satisfy the model's transaction schema."""


class ArtifactError(ValueError):
    """A serving bundle is missing, damaged, or incompatible."""


def _numeric(series: pd.Series) -> pd.Series:
    try:
        if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_timedelta64_dtype(series):
            raise ValueError("date and duration values are unsupported")
        values = pd.to_numeric(series, errors="raise")
        if pd.api.types.is_complex_dtype(values):
            raise ValueError("complex values are unsupported")
        if np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError("infinite values are unsupported")
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{series.name} must contain finite numeric or missing values") from exc
    return values


def _validate_input(df: pd.DataFrame, required=()) -> tuple[list, np.ndarray]:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("score expects a pandas DataFrame")
    if not df.columns.is_unique:
        raise PredictionInputError("Input column names must be unique")
    if len(df) == 0:
        return [], np.empty(0)
    missing = set((*required, xb.ID_COL, xb.AMOUNT_COL)) - set(df.columns)
    if missing:
        raise PredictionInputError(f"Missing required columns: {', '.join(sorted(missing))}")
    ids = df[xb.ID_COL].tolist()
    if any(type(value) not in (int, str) or value == "" for value in ids):
        raise PredictionInputError("TransactionID must be an integer or nonempty string")
    raw_amount = df[xb.AMOUNT_COL]
    if raw_amount.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise PredictionInputError("TransactionAmt must be numeric, not boolean")
    try:
        amount = _numeric(raw_amount).to_numpy(dtype=float, na_value=np.nan)
    except ValueError as exc:
        raise PredictionInputError("TransactionAmt must be finite, nonnegative, and present") from exc
    if not np.isfinite(amount).all() or (amount < 0).any():
        raise PredictionInputError("TransactionAmt must be finite, nonnegative, and present")
    return ids, amount


@dataclass(frozen=True)
class XGBoostPreprocessor:
    feature_set: str
    raw_columns: list[str]
    feature_names: list[str]
    category_levels: dict[str, list[str]]
    frequency_maps: dict[str, dict[str, int]]
    numeric_dtypes: dict[str, str]

    def __post_init__(self):
        if self.feature_set not in SERVING_FEATURE_SETS:
            raise ValueError("Unsupported XGBoost feature set")
        for names in (self.raw_columns, self.feature_names):
            if not names or any(not isinstance(name, str) or not name for name in names) or len(names) != len(set(names)):
                raise ValueError("Preprocessing column names must be nonempty and unique")
        raw = set(self.raw_columns)
        features = set(self.feature_names)
        if "bias" in features or raw & (DROPPED_COLUMNS - {xb.TIME_COL}) or features & DROPPED_COLUMNS:
            raise ValueError("Preprocessing schema contains reserved columns")
        expected_maps = raw & set(xb.FREQ_COLS) if self.feature_set == "fe_v2" else set()
        if self.frequency_maps.keys() != expected_maps:
            raise ValueError("Frequency maps do not match the input feature set")
        for counts in self.frequency_maps.values():
            if any(not isinstance(key, str) or type(count) is not int or count < 1 for key, count in counts.items()):
                raise ValueError("Frequency maps must have string keys and positive integer counts")
        if not self.numeric_dtypes.keys() <= raw:
            raise ValueError("Numeric dtypes refer to missing raw fields")
        for dtype in self.numeric_dtypes.values():
            if pd.api.types.pandas_dtype(dtype).kind not in "biuf":
                raise ValueError(f"Unsupported numeric dtype: {dtype}")
        if xb.AMOUNT_COL not in self.numeric_dtypes:
            raise ValueError("The preprocessor must contain a numeric transaction amount")
        engineered = pd.DataFrame(columns=self.raw_columns, dtype=float)
        if self.feature_set == "fe_v2":
            if xb.TIME_COL not in self.numeric_dtypes:
                raise ValueError("fe_v2 requires a numeric TransactionDT")
            xb.apply_features_v2(engineered, {col: {} for col in self.frequency_maps})
        if features != set(engineered) - {xb.TIME_COL}:
            raise ValueError("Feature names do not match the preprocessing configuration")
        if self.category_levels.keys() != (raw - self.numeric_dtypes.keys()) & features:
            raise ValueError("Categorical levels do not match the raw feature schema")
        for levels in self.category_levels.values():
            if any(not isinstance(level, str) for level in levels) or len(levels) != len(set(levels)):
                raise ValueError("Categorical levels must be unique strings")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the saved input schema and training-only mappings."""
        frame = df.loc[:, self.raw_columns].copy()
        for col, dtype in self.numeric_dtypes.items():
            kind = pd.api.types.pandas_dtype(dtype).kind
            try:
                if kind == "b":
                    frame[col] = frame[col].astype("boolean")
                else:
                    values = _numeric(frame[col])
                    # Nullable wide integers retain integer keys even with missing values.
                    target = {"i": "Int64", "u": "UInt64"}.get(kind, dtype)
                    frame[col] = values.astype(target)
                    if np.isinf(frame[col].to_numpy(dtype=float, na_value=np.nan)).any():
                        raise ValueError("Value exceeds fitted numeric dtype")
            except (ValueError, TypeError, OverflowError) as exc:
                raise PredictionInputError(f"Invalid value for numeric feature {col}") from exc
        if self.feature_set == "fe_v2":
            if frame[xb.TIME_COL].isna().any():
                raise PredictionInputError("TransactionDT must be present for fe_v2")
            xb.apply_features_v2(frame, self.frequency_maps)
        for col, levels in self.category_levels.items():
            frame[col] = xb.apply_category_levels(frame[col], levels)
        return frame.loc[:, self.feature_names]


def fit_xgboost_preprocessor(train: pd.DataFrame, *, feature_set: str = "fe_v2") -> XGBoostPreprocessor:
    """Capture preprocessing from the exact original training frame, offline."""
    if feature_set not in SERVING_FEATURE_SETS:
        raise ValueError("Unsupported XGBoost feature set")
    if len(train) == 0 or not train.columns.is_unique:
        raise ValueError("A nonempty training frame with unique columns is required")
    raw = [col for col in train if col not in DROPPED_COLUMNS or (col == xb.TIME_COL and feature_set == "fe_v2")]
    numeric = {col: str(train[col].dtype) for col in raw if pd.api.types.is_numeric_dtype(train[col])}
    maps = xb.fit_frequency_maps(train) if feature_set == "fe_v2" else {}
    sample_schema = train.iloc[:0].loc[:, raw].copy()
    if feature_set == "fe_v2":
        xb.apply_features_v2(sample_schema, {col: {} for col in maps})
    names = [col for col in sample_schema if col != xb.TIME_COL]
    levels = {col: xb.category_levels(train[col]) for col in names if col in raw and col not in numeric}
    return XGBoostPreprocessor(feature_set, raw, names, levels, maps, numeric)


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class PlattCalibration:
    slope: float
    intercept: float

    def __post_init__(self):
        if not _number(self.slope) or self.slope <= 0 or not _number(self.intercept):
            raise ValueError("Platt calibration needs a positive finite slope and finite intercept")


@dataclass(frozen=True)
class OperatingPolicy:
    status: str
    ranking: str
    threshold: float

    def __post_init__(self):
        if self.status not in ("provisional", "final") or self.ranking not in ("score", "probability", "expected_loss"):
            raise ValueError("Invalid operating policy status or ranking")
        if not _number(self.threshold) or self.threshold < 0 or (self.ranking != "expected_loss" and self.threshold > 1):
            raise ValueError("Operating threshold is outside the ranking scale")


@dataclass(frozen=True)
class CostConfig:
    chargeback_fee: float | None = None
    review_cost: float | None = None

    def __post_init__(self):
        for cost in (self.chargeback_fee, self.review_cost):
            if cost is not None and (not _number(cost) or cost < 0):
                raise ValueError("Costs must be finite nonnegative numbers")


class ModelBackend(Protocol):
    """Return one bounded score and reason list per model-ready input row."""

    def predict(self, features: pd.DataFrame) -> tuple[np.ndarray, list[list[dict]]]: ...


class Preprocessor(Protocol):
    raw_columns: list[str]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...


class XGBoostBackend:
    def __init__(
        self, booster: xgb.Booster, preprocessor: XGBoostPreprocessor,
        iteration_range: tuple[int, int] | None = None,
    ):
        learner = json.loads(booster.save_config())["learner"]
        if learner["objective"]["name"] != "binary:logistic" or learner["gradient_booster"]["name"] != "gbtree":
            raise ArtifactError("Only binary logistic XGBoost gbtree boosters are supported")
        if booster.feature_names != preprocessor.feature_names:
            raise ArtifactError("Booster feature names or ordering differ from the manifest")
        types = booster.feature_types
        if types is None or {name for name, kind in zip(booster.feature_names, types, strict=True) if kind == "c"} != preprocessor.category_levels.keys():
            raise ArtifactError("Booster categorical feature types differ from the manifest")
        rounds = explain.prediction_iteration_range(booster) if iteration_range is None else iteration_range
        if (
            len(rounds) != 2
            or not all(type(i) is int for i in rounds)
            or not 0 <= rounds[0] < rounds[1] <= booster.num_boosted_rounds()
        ):
            raise ArtifactError("Invalid booster iteration range")
        self.booster = booster
        self.iteration_range = tuple(rounds)
        self.feature_names = tuple(preprocessor.feature_names)

    def predict(self, features: pd.DataFrame):
        if tuple(features.columns) != self.feature_names:
            raise ValueError("Model feature order differs from the fitted booster")
        matrix = xgb.DMatrix(features, enable_categorical=True)
        scores = self.booster.predict(matrix, iteration_range=self.iteration_range)
        shap = explain.shap_values(self.booster, features, iteration_range=self.iteration_range)
        return scores, explain.reason_codes(shap)


class Predictor:
    """Reusable scoring pipeline with an injectable model backend."""

    def __init__(
        self, backend: ModelBackend, preprocessor: Preprocessor, *, model_id: str, split_id: str,
        calibration: PlattCalibration | None = None, costs: CostConfig | None = None,
        policy: OperatingPolicy | None = None,
    ):
        if any(not isinstance(value, str) or not value.strip() for value in (model_id, split_id)):
            raise ValueError("model_id and split_id must be nonempty strings")
        self.costs = costs if costs is not None else CostConfig()
        if policy is not None:
            if policy.ranking != "score" and calibration is None:
                raise ValueError("Probability and expected-loss policies require calibration")
            if policy.ranking == "expected_loss" and self.costs.chargeback_fee is None:
                raise ValueError("Expected-loss policies require an explicit chargeback fee")
        self.backend = backend
        self.preprocessor = preprocessor
        self.model_id = model_id
        self.split_id = split_id
        self.calibration = calibration
        self.policy = policy

    def score(self, df: pd.DataFrame) -> list[dict]:
        ids, amount = _validate_input(df, self.preprocessor.raw_columns)
        if not ids:
            return []
        scores, reasons = self.backend.predict(self.preprocessor.transform(df))
        scores = np.asarray(scores, dtype=float)
        if scores.shape != (len(ids),) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("Backend must return one finite score in [0, 1] per transaction")
        probability = loss = flagged = None
        if self.calibration is not None:
            probability = thresholds.apply_platt(scores, self.calibration.slope, self.calibration.intercept)
            if self.costs.chargeback_fee is not None:
                loss = thresholds.expected_loss(probability, amount, self.costs.chargeback_fee)
                if not np.isfinite(loss).all():
                    raise PredictionInputError("Expected loss is outside the supported numeric range")
        if self.policy is not None:
            ranking = {"score": scores, "probability": probability, "expected_loss": loss}[self.policy.ranking]
            flagged = ranking >= self.policy.threshold
        return [
            _response(
                transaction_id, float(value), row_reasons, self.model_id, "model", self.policy,
                None if probability is None else float(probability[i]),
                None if loss is None else float(loss[i]), None if flagged is None else bool(flagged[i]),
            )
            for i, (transaction_id, value, row_reasons) in enumerate(zip(ids, scores, reasons, strict=True))
        ]


def _response(transaction_id, score, reasons, model_id, mode, policy=None, probability=None, loss=None, flagged=None):
    return {
        "TransactionID": transaction_id, "fraud_score": score, "fraud_probability": probability,
        "expected_loss": loss, "flagged": flagged, "reasons": reasons, "model_id": model_id, "mode": mode,
        "policy_status": policy.status if policy is not None else "unconfigured",
        "ranking_rule": policy.ranking if policy is not None else None,
        "operating_threshold": policy.threshold if policy is not None else None,
    }


class MockPredictor:
    """Explicit synthetic response source for API and dashboard development."""

    def score(self, df: pd.DataFrame) -> list[dict]:
        ids, _ = _validate_input(df)
        return [_response(transaction_id, 0.5, [], "mock", "mock") for transaction_id in ids]


def _model_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_xgboost_artifact(
    directory: str | Path, booster: xgb.Booster, preprocessor: XGBoostPreprocessor, *,
    model_id: str, split_id: str, calibration: PlattCalibration | None = None,
    costs: CostConfig | None = None, policy: OperatingPolicy | None = None,
    iteration_range: tuple[int, int] | None = None, metadata: dict | None = None,
) -> Path:
    """Export an already fitted booster and preprocessing to a new directory."""
    backend = XGBoostBackend(booster, preprocessor, iteration_range)
    predictor = Predictor(backend, preprocessor, model_id=model_id, split_id=split_id,
                          calibration=calibration, costs=costs, policy=policy)
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"Artifact directory already exists: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=".fraud-export-") as temporary:
        staged = Path(temporary) / "artifact"
        staged.mkdir()
        model_path = staged / MODEL_FILE
        booster.save_model(model_path)
        manifest = {
            "schema_version": SCHEMA_VERSION, "backend": "xgboost",
            "model_sha256": _model_digest(model_path), "model_id": model_id, "split_id": split_id,
            "metadata": {} if metadata is None else metadata, "export_xgboost_version": xgb.__version__,
            "iteration_range": backend.iteration_range, "preprocessing": asdict(preprocessor),
            "calibration": None if calibration is None else {"method": "platt", **asdict(calibration)},
            "costs": asdict(predictor.costs), "operating_policy": None if policy is None else asdict(policy),
        }
        (staged / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.rename(directory)
    return directory


def load_predictor(directory: str | Path) -> Predictor:
    """Load and validate an XGBoost serving bundle. Fail closed on errors."""
    path = Path(directory)
    try:
        manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
        if manifest["schema_version"] != SCHEMA_VERSION or manifest["backend"] != "xgboost":
            raise ArtifactError("Unsupported artifact schema version or backend")
        model_path = path / MODEL_FILE
        if _model_digest(model_path) != manifest["model_sha256"]:
            raise ArtifactError("Model checksum does not match the manifest")
        prep = XGBoostPreprocessor(**manifest["preprocessing"])
        settings = manifest["calibration"]
        calibration = None
        if settings is not None:
            method = settings.pop("method")
            if method != "platt":
                raise ArtifactError(f"Unsupported calibration: {method}")
            calibration = PlattCalibration(**settings)
        settings = manifest["operating_policy"]
        policy = OperatingPolicy(**settings) if settings is not None else None
        booster = xgb.Booster()
        booster.load_model(model_path)
        backend = XGBoostBackend(booster, prep, tuple(manifest["iteration_range"]))
        return Predictor(
            backend, prep, model_id=manifest["model_id"], split_id=manifest["split_id"],
            calibration=calibration, costs=CostConfig(**manifest["costs"]), policy=policy,
        )
    except (OSError, ValueError, KeyError, AttributeError, TypeError, xgb.core.XGBoostError) as exc:
        raise ArtifactError(f"Unable to load model artifact at {path}: {exc}") from exc


def score(
    df: pd.DataFrame, *, predictor: Predictor | MockPredictor | None = None,
    artifact_dir: str | Path | None = None, mock: bool = False,
) -> list[dict]:
    """Score a DataFrame with an explicit predictor, configured bundle or mock."""
    if type(mock) is not bool:
        raise TypeError("mock must be a boolean")
    if sum((predictor is not None, artifact_dir is not None, mock)) > 1:
        raise ValueError("Pass one of predictor, artifact_dir, or mock=True")
    if mock:
        return MockPredictor().score(df)
    if predictor is None:
        directory = artifact_dir if artifact_dir is not None else os.environ.get("FRAUD_MODEL_DIR")
        if not directory:
            raise ArtifactError("Set FRAUD_MODEL_DIR or pass artifact_dir for real scoring")
        predictor = load_predictor(directory)
    return predictor.score(df)
