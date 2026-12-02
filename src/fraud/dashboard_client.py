"""HTTP and CSV adapters for the Streamlit dashboard."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from io import StringIO

import httpx
from pydantic import TypeAdapter, ValidationError

from fraud.api import MAX_BATCH_SIZE, Health, Prediction, Samples, Transaction

DEFAULT_API_URL = "http://127.0.0.1:8000"
_PREDICTIONS = TypeAdapter(list[Prediction])


class DashboardError(ValueError):
    """A safe error suitable for display in the dashboard."""


class ScoringClient:
    def __init__(self, base_url=DEFAULT_API_URL, *, timeout=15.0, transport=None):
        try:
            parsed = httpx.URL(base_url.strip())
        except httpx.InvalidURL as exc:
            raise DashboardError("Set a valid HTTP or HTTPS API URL.") from exc
        if parsed.scheme not in ("http", "https") or not parsed.host or parsed.userinfo or parsed.query or parsed.fragment:
            raise DashboardError("Set an HTTP or HTTPS API URL without credentials, query, or fragment.")
        self.http = httpx.Client(
            base_url=parsed, timeout=timeout, transport=transport, trust_env=False,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.http.close()

    def _request(self, method, path, *, payload=None, accept_unready=False):
        try:
            options = {"timeout": 2.0} if method == "GET" else {}
            response = self.http.request(method, path, json=payload, **options)
        except httpx.TimeoutException as exc:
            raise DashboardError("The scoring API timed out. Try again when it responds.") from exc
        except httpx.RequestError as exc:
            raise DashboardError("The scoring API is unreachable. Check its URL and that FastAPI is running.") from exc
        if response.status_code != 200 and not (accept_unready and response.status_code == 503):
            messages = {
                413: "The API rejected the batch size.",
                422: "The API rejected the transaction fields. Check the model's required columns and values.",
                500: "The scoring API could not return predictions.",
                503: "The scoring API has no usable predictor.",
            }
            raise DashboardError(messages.get(response.status_code, f"Unexpected API response (HTTP {response.status_code})."))
        try:
            return response.json()
        except ValueError as exc:
            raise DashboardError("The scoring API returned invalid JSON.") from exc

    def health(self) -> Health:
        try:
            return Health.model_validate(self._request("GET", "/health", accept_unready=True))
        except ValidationError as exc:
            raise DashboardError("The API returned an invalid health response.") from exc

    def samples(self) -> list[dict]:
        data = self._request("GET", "/samples")
        if not isinstance(data, dict) or data.get("synthetic") is not True:
            raise DashboardError("The API did not identify the samples as synthetic.")
        try:
            return [row.model_dump() for row in Samples.model_validate(data).transactions]
        except ValidationError as exc:
            raise DashboardError("The API returned an invalid sample response.") from exc

    def score(self, transactions: dict | list[dict]) -> list[Prediction]:
        data = self._request("POST", "/score", payload=transactions)
        expected = transactions if isinstance(transactions, list) else [transactions]
        try:
            predictions = _PREDICTIONS.validate_python(data)
        except ValidationError as exc:
            raise DashboardError("The API returned an invalid prediction response.") from exc
        if [p.TransactionID for p in predictions] != [row["TransactionID"] for row in expected]:
            raise DashboardError("The API response did not match the submitted transaction order.")
        return predictions


def validate_transaction(row) -> dict:
    """Validate the transport schema. The API validates the artifact-specific fields."""
    try:
        return Transaction.model_validate(row).model_dump()
    except ValidationError as exc:
        raise DashboardError("Use a transaction with a valid ID, nonnegative amount, and scalar features.") from exc


def parse_transactions_csv(content: bytes) -> list[dict]:
    """Read CSV text without inferring or changing transaction IDs or feature codes."""
    try:
        reader = csv.reader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        headers = [name.strip() for name in next(reader, [])]
        if not headers or not all(headers) or len(set(headers)) != len(headers):
            raise DashboardError("The CSV needs unique, nonempty column names.")
        if not {"TransactionID", "TransactionAmt"}.issubset(headers):
            raise DashboardError("The CSV must include TransactionID and TransactionAmt.")
        rows = []
        for values in reader:
            if not values or all(not field.strip() for field in values):
                continue
            if len(values) != len(headers):
                raise DashboardError(f"CSV line {reader.line_num} has the wrong number of fields.")
            try:
                rows.append(validate_transaction({
                    key: value if value.strip() else None for key, value in zip(headers, values, strict=True)
                }))
            except DashboardError as exc:
                raise DashboardError(f"CSV line {reader.line_num}: {exc}") from exc
    except (UnicodeError, csv.Error) as exc:
        raise DashboardError("Upload a valid UTF-8 CSV file.") from exc
    if not rows:
        raise DashboardError("The CSV contains no transactions.")
    return rows


@dataclass
class BatchResult:
    predictions: list[dict]
    failures: list[dict]

    def frame(self) -> list[dict]:
        return sorted(self.predictions + self.failures, key=lambda row: row["input_row"])

    def queue_blocker(self) -> str | None:
        """Check whether a complete batch came from one comparable scoring configuration."""
        if self.failures:
            return "Score every row successfully before building a review queue."
        if not self.predictions or any(row["mode"] != "model" for row in self.predictions):
            return "Build a queue with real model scores."
        configurations = {
            (row["model_id"], row["policy_status"], row["ranking_rule"], row["operating_threshold"])
            for row in self.predictions
        }
        if len(configurations) != 1:
            return "The model or cutoff changed during scoring. Score the entire batch again."
        if not any(all(row[field] is not None for row in self.predictions)
                   for field in ("fraud_probability", "expected_loss")):
            return "The batch needs calibrated probability or expected loss for every payment."
        return None


def download_csv(rows: list[dict]) -> str:
    """Escape spreadsheet formulas in exported text while preserving score values."""
    columns = list(dict.fromkeys(column for row in rows for column in row))
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, columns)
    writer.writeheader()
    for row in rows:
        escaped = {
            column: "'" + value
            if isinstance(value, str) and (value.startswith(("\t", "\r", "\n"))
                                           or value.lstrip().startswith(("=", "+", "-", "@")))
            else value
            for column, value in row.items()
        }
        writer.writerow(escaped)
    return buffer.getvalue()


def score_batches(client: ScoringClient, rows: list[dict]) -> BatchResult:
    """Score contiguous API-sized chunks and retain the positions of failed rows."""
    result = BatchResult(predictions=[], failures=[])
    for start in range(0, len(rows), MAX_BATCH_SIZE):
        chunk = rows[start:start + MAX_BATCH_SIZE]
        try:
            predictions = client.score(chunk)
        except DashboardError as exc:
            result.failures.extend(
                {"input_row": start + i + 1, "TransactionID": row["TransactionID"],
                 "status": "Failed", "error": str(exc)}
                for i, row in enumerate(chunk)
            )
        else:
            for i, prediction in enumerate(predictions):
                values = prediction.model_dump()
                values["reasons"] = " | ".join(
                    f"{reason.code}: {reason.description} (+{reason.shap_contribution:.4f})"
                    for reason in prediction.reasons
                )
                result.predictions.append({"input_row": start + i + 1, "status": "Scored", **values})
    return result


def mode_label(mode: str) -> str:
    return "Mock · simulated scoring" if mode == "mock" else "Model · real scoring"


def flag_label(flagged: bool | None) -> str:
    if flagged is None:
        return "Unavailable"
    return "Flagged for review" if flagged else "Below review threshold"
