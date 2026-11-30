"""
Feature attribution for the tuned XGBoost model (October Task #18).

Uses XGBoost's built-in TreeSHAP (`pred_contribs=True`), which gives exact
SHAP values for tree ensembles, so no extra library is needed. Each value is
a feature's contribution to one transaction's log-odds of fraud, and the
contributions plus a bias term add up to the model's raw score.

Outputs tie the attributions back to the business framing in
docs/business_objective.md:

- global importance (mean |SHAP|) per feature and per feature family,
- the most common top reasons among transactions the model would send to
  review at the 1% operating point,
- missed frauds: what the model saw for the largest frauds it scored low.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import xgboost as xgb

# Plain-language meaning of each feature family. Most columns are anonymized by
# Vesta, so these follow the Kaggle data description and our EDA, not exact
# definitions.
FAMILIES = [
    (r"^TransactionAmt$|^amt_", "Amount", "How much is being spent, and odd amounts (cents pattern)"),
    (r"^ProductCD$", "Product", "Which product or channel the purchase is for"),
    (r"^card\d(_freq)?$", "Card", "Card issuer, type and network, and how common the card group is"),
    (r"^addr\d(_freq)?$|^dist\d$", "Address", "Billing region and country, and distances between addresses"),
    (r"emaildomain", "Email", "Purchaser and recipient email providers"),
    (r"^C\d+$", "Counts (C)", "How many addresses, cards or accounts are linked to this payment (velocity)"),
    (r"^D\d+(_norm)?$", "Time deltas (D)", "Days since earlier events, such as the card's first use"),
    (r"^M\d$", "Match checks (M)", "Whether details such as name and address match"),
    (r"^V\d+$", "Vesta features (V)", "Vesta's engineered counts, rankings and relationships"),
    (r"^id_\d+(_freq)?$|^Device", "Device / identity", "Device, browser, OS and network fingerprint"),
    (r"^hour$", "Time of day", "Hour the transaction happened"),
    (r"^has_identity$", "Identity present", "Whether an identity record exists at all"),
]


def family_of(feature: str) -> str:
    for pattern, name, _ in FAMILIES:
        if re.search(pattern, feature):
            return name
    return "Other"


FAMILY_MEANING = {name: meaning for _, name, meaning in FAMILIES}


# Keep the October display families stable for archived tables and plots.
# The analyst taxonomy separates device fields from other identity fields.
REASON_DESCRIPTIONS = {
    "LINKED_ACTIVITY": "Patterns in linkage or activity counts raised the model's risk score.",
    "ACCOUNT_TIMING": "Timing patterns associated with card or account activity raised the model's risk score.",
    "DEVICE_BROWSER": "Device or browser characteristics raised the model's risk score.",
    "TRANSACTION_AMOUNT": "Transaction amount characteristics raised the model's risk score.",
    "CARD_CHARACTERISTICS": "Card-related characteristics raised the model's risk score.",
    "ADDRESS_CHARACTERISTICS": "Address-related characteristics raised the model's risk score.",
    "EMAIL_CHARACTERISTICS": "Email-related characteristics raised the model's risk score.",
    "PRODUCT_CHANNEL": "Product or channel characteristics raised the model's risk score.",
    "IDENTITY_INFORMATION": "Identity-related information or its availability raised the model's risk score.",
    "MATCH_CHECKS": "Match-check signals raised the model's risk score.",
    "TIME_OF_DAY": "The transaction's time of day raised the model's risk score.",
    "VESTA_INDICATORS": "Anonymized Vesta indicators raised the model's risk score.",
    "UNKNOWN_FEATURES": "Features without an analyst mapping raised the model's risk score.",
}

_FAMILY_CODES = {
    "Counts (C)": "LINKED_ACTIVITY",
    "Time deltas (D)": "ACCOUNT_TIMING",
    "Amount": "TRANSACTION_AMOUNT",
    "Card": "CARD_CHARACTERISTICS",
    "Address": "ADDRESS_CHARACTERISTICS",
    "Email": "EMAIL_CHARACTERISTICS",
    "Product": "PRODUCT_CHANNEL",
    "Identity present": "IDENTITY_INFORMATION",
    "Match checks (M)": "MATCH_CHECKS",
    "Time of day": "TIME_OF_DAY",
    "Vesta features (V)": "VESTA_INDICATORS",
}


def reason_code_for_feature(feature: str) -> str:
    """Map a model feature to the analyst taxonomy."""
    feature = re.sub(r"^id-", "id_", feature)
    if re.match(r"^Device|^id_(30|31|33)(_freq)?$", feature):
        return "DEVICE_BROWSER"
    family = family_of(feature)
    if family == "Device / identity":
        return "IDENTITY_INFORMATION"
    return _FAMILY_CODES.get(family, "UNKNOWN_FEATURES")


def reason_codes(shap: pd.DataFrame, k: int = 3) -> list[list[dict[str, str | float]]]:
    """Return up to k positive, distinct reasons per row, in input row order."""
    if not 0 <= k <= 3:
        raise ValueError("k must be between 0 and 3")
    features = shap.drop(columns="bias").astype(float)
    if features.shape[1] == 0:
        return [[] for _ in shap.index]
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Feature SHAP contributions must be finite")
    totals = features.T.groupby(reason_code_for_feature, sort=True).sum().T
    if not np.isfinite(totals.to_numpy()).all():
        raise ValueError("Aggregated SHAP contributions must be finite")
    output = []
    for row in totals.itertuples(index=False, name=None):
        positive = [(code, value) for code, value in zip(totals.columns, row) if value > 0]
        ranked = sorted(positive, key=lambda item: (-item[1], item[0]))
        output.append([
            {"code": code, "description": REASON_DESCRIPTIONS[code], "shap_contribution": float(value)}
            for code, value in ranked[:k]
        ])
    return output


def prediction_iteration_range(booster: xgb.Booster) -> tuple[int, int]:
    """Return the boosting round range used by the tuned XGBoost scorer."""
    best = booster.attr("best_iteration")
    return (0, int(best) + 1 if best is not None else booster.num_boosted_rounds())


def shap_values(
    booster: xgb.Booster,
    X: pd.DataFrame,
    batch: int = 5000,
    *,
    iteration_range: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """TreeSHAP per feature plus bias, defaulting to the best scoring round."""
    if batch < 1:
        raise ValueError("batch must be positive")
    rounds = booster.num_boosted_rounds()
    start, stop = prediction_iteration_range(booster) if iteration_range is None else iteration_range
    if (start, stop) == (0, 0):
        stop = rounds
    if not 0 <= start < stop <= rounds:
        raise ValueError("iteration_range must select a nonempty range of trained rounds")

    # TreeSHAP itself requires the complete range of the supplied booster.
    scoring_booster = booster if (start, stop) == (0, rounds) else booster[start:stop]
    columns = [*X.columns, "bias"]
    if len(X) == 0:
        return pd.DataFrame(index=X.index, columns=columns, dtype=float)
    parts = []
    for i in range(0, len(X), batch):
        d = xgb.DMatrix(X.iloc[i:i + batch], enable_categorical=True)
        parts.append(scoring_booster.predict(d, pred_contribs=True))
    return pd.DataFrame(np.vstack(parts), columns=columns, index=X.index)


def global_importance(shap: pd.DataFrame) -> pd.DataFrame:
    s = shap.drop(columns="bias")
    imp = s.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").to_frame()
    total = imp["mean_abs_shap"].sum()
    imp["share"] = imp["mean_abs_shap"] / total if total else 0.0
    imp["family"] = [family_of(f) for f in imp.index]
    return imp


def family_importance(imp: pd.DataFrame) -> pd.DataFrame:
    fam = imp.groupby("family").agg(share=("share", "sum"), features=("share", "size"))
    fam["meaning"] = [FAMILY_MEANING.get(f, "") for f in fam.index]
    return fam.sort_values("share", ascending=False)


def top_reasons(shap: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """For each row, the k features pushing hardest towards fraud."""
    s = shap.drop(columns="bias")
    vals = s.values
    idx = np.argsort(-vals, axis=1)[:, :k]
    cols = np.array(s.columns)
    out = pd.DataFrame({f"reason_{j + 1}": cols[idx[:, j]] for j in range(k)}, index=shap.index)
    for j in range(k):
        out[f"reason_{j + 1}_shap"] = vals[np.arange(len(vals)), idx[:, j]]
    return out


def reason_frequency(reasons: pd.DataFrame, by_family: bool = True) -> pd.DataFrame:
    cols = [c for c in reasons.columns if re.fullmatch(r"reason_\d", c)]
    flat = reasons[cols].stack()
    if by_family:
        flat = flat.map(family_of)
    counts = flat.value_counts()
    return pd.DataFrame({"count": counts, "share_of_reasons": counts / len(flat)})
