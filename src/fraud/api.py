"""FastAPI transport for the shared fraud prediction pipeline."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    StringConstraints,
    TypeAdapter,
)

from fraud.predict import ArtifactError, MockPredictor, PredictionInputError, Predictor, load_predictor

MAX_BATCH_SIZE = 100
MODEL_UNAVAILABLE = "Model artifacts unavailable. Configure a compatible scoring bundle and restart."
LOG = logging.getLogger(__name__)

TransactionID = StrictInt | Annotated[StrictStr, StringConstraints(min_length=1)]
Mode = Literal["model", "mock"]
PolicyStatus = Literal["unconfigured", "provisional", "final"]
Ranking = Literal["score", "probability", "expected_loss"]
JsonScalar = StrictStr | StrictInt | StrictBool | Annotated[float, Field(strict=True, allow_inf_nan=False)] | None
FiniteNonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


def _amount_input(value):
    if type(value) not in (int, float, str):
        raise ValueError("TransactionAmt must be a nonnegative number or numeric string")
    return value


class Transaction(BaseModel):
    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[str, JsonScalar] = Field(init=False)

    TransactionID: TransactionID
    TransactionAmt: Annotated[FiniteNonnegative, BeforeValidator(_amount_input)]


def _check_batch_size(value):
    if isinstance(value, list) and len(value) > MAX_BATCH_SIZE:
        raise HTTPException(413, detail=f"Send at most {MAX_BATCH_SIZE} transactions per request.")
    return value


ScoreRequest = Annotated[
    Transaction | Annotated[list[Transaction], Field(min_length=1, max_length=MAX_BATCH_SIZE)],
    BeforeValidator(_check_batch_size),
]


class Reason(BaseModel):
    code: str
    description: str
    shap_contribution: Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Prediction(BaseModel):
    TransactionID: TransactionID
    fraud_score: Probability
    fraud_probability: Probability | None
    expected_loss: FiniteNonnegative | None
    flagged: StrictBool | None
    reasons: Annotated[list[Reason], Field(max_length=3)]
    model_id: str
    mode: Mode
    policy_status: PolicyStatus
    ranking_rule: Ranking | None
    operating_threshold: FiniteNonnegative | None


class Health(BaseModel):
    status: Literal["available"] = "available"
    scoring_ready: bool
    model_ready: bool
    model_id: str | None
    mode: Mode
    policy_status: PolicyStatus


class Samples(BaseModel):
    synthetic: Literal[True] = True
    transactions: list[Transaction]


class ErrorDetail(BaseModel):
    detail: str


_PREDICTIONS = TypeAdapter(list[Prediction])


def _mock_enabled() -> bool:
    flag = os.environ.get("FRAUD_MOCK_MODE", "false").strip().lower()
    if flag not in ("false", "0", "true", "1"):
        raise RuntimeError("FRAUD_MOCK_MODE must be true, false, 1, or 0.")
    return flag in ("true", "1")


def create_app(*, predictor: Predictor | MockPredictor | None = None) -> FastAPI:
    """Build the API. Tests can inject a predictor without artifact I/O."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active = predictor
        if active is None:
            if _mock_enabled():
                active = MockPredictor()
            elif directory := os.environ.get("FRAUD_MODEL_DIR"):
                try:
                    active = load_predictor(directory)
                except ArtifactError:
                    LOG.warning("Scoring artifact could not be loaded.")
            else:
                LOG.warning("FRAUD_MODEL_DIR is unset. Scoring is unavailable.")

        mock = isinstance(active, MockPredictor)
        policy = getattr(active, "policy", None)
        app.state.health = Health(
            scoring_ready=active is not None, model_ready=active is not None and not mock,
            model_id="mock" if mock else getattr(active, "model_id", None),
            mode="mock" if mock else "model",
            policy_status=policy.status if policy is not None else "unconfigured",
        )
        app.state.predictor = active
        app.state.required_columns = tuple(getattr(getattr(active, "preprocessor", None), "raw_columns", ()))
        yield

    app = FastAPI(title="Fraud Scoring API", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # The default validation payload can echo submitted feature values.
        return JSONResponse(
            status_code=422,
            content={"detail": "Expected a transaction object or nonempty array with valid "
                               "TransactionID, TransactionAmt, and scalar feature values."},
        )

    @app.get("/health", responses={503: {"model": Health}})
    def health(request: Request, response: Response) -> Health:
        status = request.app.state.health
        if not status.scoring_ready:
            response.status_code = 503
        return status

    @app.post("/score", responses={code: {"model": ErrorDetail} for code in (413, 422, 500, 503)})
    def score_transactions(payload: Annotated[ScoreRequest, Body()], request: Request) -> list[Prediction]:
        active = request.app.state.predictor
        if active is None:
            raise HTTPException(503, detail=MODEL_UNAVAILABLE)
        transactions = payload if isinstance(payload, list) else [payload]
        records = [transaction.model_dump() for transaction in transactions]
        required = set(request.app.state.required_columns)
        for index, row in enumerate(records):
            missing = required - row.keys()
            if missing:
                columns = ", ".join(sorted(missing))
                raise HTTPException(422, detail=f"Transaction at index {index} is missing columns: {columns}.")

        try:
            predictions = active.score(pd.DataFrame(records, dtype=object))
        except PredictionInputError as exc:
            raise HTTPException(422, detail=str(exc)) from None
        except Exception:
            LOG.error("The prediction pipeline failed.")
            raise HTTPException(500, detail="Prediction failed.") from None

        try:
            results = _PREDICTIONS.validate_python(predictions)
            if [row.TransactionID for row in results] != [row.TransactionID for row in transactions]:
                raise ValueError("Prediction row count or ordering mismatch")
        except ValueError:
            LOG.error("The predictor returned an invalid response.")
            raise HTTPException(500, detail="Prediction failed.") from None
        return results

    @app.get("/samples")
    def samples(request: Request) -> Samples:
        # Preserve the mock examples and supply nulls for the real bundle's
        # other columns. These examples contain no original transaction rows.
        fields = dict.fromkeys(request.app.state.required_columns)
        transactions = [
            Transaction.model_validate({
                **fields, "TransactionID": payment_id, "TransactionAmt": amount,
                "TransactionDT": time, "ProductCD": product,
                **({"has_identity": 0} if "has_identity" in fields else {}),
            })
            for payment_id, amount, time, product in (
                ("synthetic-001", 24.50, 86400, "W"),
                ("synthetic-002", 3000.00 if fields else 319.00, 90000, "C"),
            )
        ]
        return Samples(transactions=transactions)

    return app


app = create_app()
