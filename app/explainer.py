"""Explain the binary LightGBM margin, keeping calibration and policy costs separate."""

from math import fsum

import numpy as np

from app.schemas import MODEL_FIELDS, Explanation, Reason
from fraud_detection.behavior import AMOUNT_WINDOWS, PRODUCT_WINDOWS
from fraud_detection.features_offline import ENTITIES, WINDOWS

RAW_TOLERANCE = 1e-9
PERIODS = {
    "1h": "trong 1 giờ qua",
    "6h": "trong 6 giờ qua",
    "24h": "trong 24 giờ qua",
    "7d": "trong 7 ngày qua",
    "30d": "trong 30 ngày qua",
    "all": "từ đầu lịch sử",
}


def _behavior_labels() -> dict[str, str]:
    """Name the engineered features without inferring a high/low value from a SHAP sign."""
    labels = {}
    for _, prefix, gap in ENTITIES:
        entity = "UID" if prefix == "uid" else "thiết bị"
        labels[gap] = f"Thời gian từ giao dịch trước của cùng {entity}"
        labels[f"is_missing_{prefix}"] = f"Tình trạng thiếu thông tin {entity}"
        labels[f"is_new_{prefix}"] = f"Trạng thái xuất hiện lần đầu của {entity}"
        for window in WINDOWS:
            context = f"của cùng {entity} {PERIODS[window]}"
            labels[f"{prefix}_txn_count_{window}"] = f"Số giao dịch {context}"
            labels[f"{prefix}_amt_sum_{window}"] = f"Tổng số tiền giao dịch {context}"
        for window in AMOUNT_WINDOWS:
            for stat, word in (("mean", "trung bình"), ("max", "lớn nhất")):
                basis = f"{word} của cùng {entity} {PERIODS[window]}"
                labels[f"{prefix}_{stat}_amt_{window}"] = f"Số tiền {basis}"
                labels[f"{prefix}_amt_over_{stat}_{window}"] = (
                    f"Tỷ lệ số tiền hiện tại so với số tiền {basis}"
                )
    for window in PRODUCT_WINDOWS:
        context = f"của cùng nhóm sản phẩm {PERIODS[window]}"
        labels[f"product_txn_count_{window}"] = f"Số giao dịch {context}"
        labels[f"product_mean_amt_{window}"] = f"Số tiền trung bình {context}"
        labels[f"product_amt_over_mean_{window}"] = (
            f"Tỷ lệ số tiền hiện tại so với mức trung bình {context}"
        )
    return labels


LABELS = {
    "TransactionAmt": "Số tiền giao dịch",
    "TransactionDT": "Thời điểm giao dịch",
    "ProductCD": "Nhóm sản phẩm",
    "P_emaildomain": "Tên miền email của người thanh toán",
    "R_emaildomain": "Tên miền email của người nhận",
    "DeviceType": "Loại thiết bị",
    "DeviceInfo": "Thông tin thiết bị",
    **_behavior_labels(),
}


def _reason(name: str, value: float) -> Reason:
    return Reason(
        feature=name,
        code=name if name in LABELS else "ANONYMOUS",
        label=LABELS.get(name, f"Đặc trưng ẩn danh {name}"),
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
