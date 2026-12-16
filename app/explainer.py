"""Explain the binary LightGBM margin, keeping calibration and policy costs separate."""

from math import fsum

import numpy as np

from app.schemas import MODEL_FIELDS, Explanation, Reason
from fraud_detection.behavior import AMOUNT_WINDOWS, PRODUCT_WINDOWS
from fraud_detection.features_offline import ENTITIES, WINDOWS

RAW_TOLERANCE = 1e-9
PERIODS = {
    "1h": "in the past hour",
    "6h": "in the past 6 hours",
    "24h": "in the past 24 hours",
    "7d": "in the past 7 days",
    "30d": "in the past 30 days",
    "all": "across all prior events",
}


def _behavior_labels() -> dict[str, str]:
    """Describe features without interpreting the sign as a high or low value."""
    labels = {}
    for _, prefix, gap in ENTITIES:
        entity = "UID" if prefix == "uid" else "device"
        labels[gap] = f"Time since the last transaction for this {entity}"
        labels[f"is_missing_{prefix}"] = f"Missing {entity} indicator"
        labels[f"is_new_{prefix}"] = f"First appearance of this {entity}"
        for window in WINDOWS:
            context = f"for this {entity} {PERIODS[window]}"
            labels[f"{prefix}_txn_count_{window}"] = f"Transaction count {context}"
            labels[f"{prefix}_amt_sum_{window}"] = f"Total amount {context}"
        for window in AMOUNT_WINDOWS:
            for stat, word in (("mean", "average"), ("max", "maximum")):
                basis = f"{word} amount for this {entity} {PERIODS[window]}"
                labels[f"{prefix}_{stat}_amt_{window}"] = basis[0].upper() + basis[1:]
                labels[f"{prefix}_amt_over_{stat}_{window}"] = (
                    f"Current amount divided by the {basis}"
                )
    for window in PRODUCT_WINDOWS:
        context = f"for this product group {PERIODS[window]}"
        labels[f"product_txn_count_{window}"] = f"Transaction count {context}"
        labels[f"product_mean_amt_{window}"] = f"Average amount {context}"
        labels[f"product_amt_over_mean_{window}"] = (
            f"Current amount divided by the average {context}"
        )
    return labels


LABELS = {
    "TransactionAmt": "Transaction amount",
    "TransactionDT": "Transaction time",
    "ProductCD": "Product group",
    "P_emaildomain": "Payer email domain",
    "R_emaildomain": "Recipient email domain",
    "DeviceType": "Device type",
    "DeviceInfo": "Device information",
    **_behavior_labels(),
}


def feature_label(name: str) -> str:
    return LABELS.get(name, f"Anonymous feature {name}")


def _reason(name: str, value: float) -> Reason:
    return Reason(
        feature=name,
        code=name if name in LABELS else "ANONYMOUS",
        label=feature_label(name),
        contribution=value,
    )


def summarize(names: tuple[str, ...], contributions: np.ndarray, raw_score: float) -> Explanation:
    """Check the complete row, then rank individual features. The final value is the bias."""
    row = np.asarray(contributions, dtype=np.float64)
    if row.shape != (len(names) + 1,) or not np.isfinite(row).all() or not np.isfinite(raw_score):
        raise ValueError("Invalid contribution row or raw score")
    if abs(fsum(row) - raw_score) >= RAW_TOLERANCE:
        raise ValueError("Contributions and bias do not reconstruct the LightGBM margin")

    values = row[:-1]
    # Stable sorting breaks ties by encoder order, without rounding or padding.
    top = np.argsort(-values, kind="stable")[:3]
    selected = [i for i in top if values[i] > 0]
    return Explanation(
        raw_score=raw_score,
        base_value=row[-1],
        other_contribution=fsum(value for i, value in enumerate(values) if i not in selected),
        reasons=[_reason(names[i], values[i]) for i in selected],
    )


def explain(model, matrix: np.ndarray, probability: float) -> Explanation:
    """Use the exact same encoded transaction for prediction and local contributions."""
    if matrix.shape != (1, len(MODEL_FIELDS)) or not 0 <= probability <= 1:
        raise ValueError("Expected one encoded transaction and its uncalibrated probability")
    margin = model.predict(matrix, raw_score=True, num_threads=1)
    contributions = model.predict(matrix, pred_contrib=True, num_threads=1)
    if margin.shape != (1,) or contributions.shape != (1, len(MODEL_FIELDS) + 1):
        raise ValueError("Unexpected binary LightGBM prediction shape")
    explanation = summarize(MODEL_FIELDS, contributions[0], float(margin[0]))
    uncalibrated = np.exp(-np.logaddexp(0, -explanation.raw_score))
    if abs(uncalibrated - probability) >= 1e-12:
        raise ValueError("Margin and uncalibrated probability disagree")
    return explanation
