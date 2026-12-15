"""Check LightGBM additivity on Calibration and verify the API's ranked explanations."""

import argparse
import json
from math import fsum
from pathlib import Path

import numpy as np

from app.day16 import ROWS, TOLERANCE, calibration_prefix, verify_api
from app.explainer import RAW_TOLERANCE
from app.schemas import MODEL_FIELDS
from app.scoring import artifact_dir, load_scorer
from fraud_detection.baselines import transform


def verify_response(explanation: dict, values: np.ndarray, margin: float) -> float:
    """Independently rank the batch contributions and reconstruct the public response."""
    positive = [i for i, value in enumerate(values[:-1]) if value > 0]
    top = sorted(positive, key=lambda i: (-values[i], i))[:3]
    reasons = explanation["reasons"]
    if [reason["feature"] for reason in reasons] != [MODEL_FIELDS[i] for i in top]:
        raise ValueError("API reason ranking differs from batch LightGBM")
    shown = [reason["contribution"] for reason in reasons]
    np.testing.assert_allclose(shown, values[top], rtol=0, atol=RAW_TOLERANCE)
    total = fsum([explanation["base_value"], explanation["other_contribution"], *shown])
    error = max(
        abs(total - margin),
        abs(explanation["raw_score"] - margin),
        abs(explanation["base_value"] - values[-1]),
    )
    if not error < RAW_TOLERANCE:
        raise ValueError("Invalid contribution breakdown in API response")
    return float(error)


def audit(data_dir: Path) -> dict:
    directory = artifact_dir()
    events, expected = calibration_prefix(data_dir, directory, rows=None)
    summary, responses = verify_api(directory, events.head(ROWS), expected.head(ROWS))
    model = load_scorer(directory).model
    encoder = json.loads((directory / "encoder.json").read_text(encoding="utf-8"))
    matrix = transform(events, encoder)
    reference = expected["tuned"].to_numpy()
    max_margin_error = max_probability_error = max_api_error = 0.0

    # Keep the dense contribution matrix bounded and never persist individual rows.
    batch_size = 4096
    for start in range(0, len(matrix), batch_size):
        stop = min(start + batch_size, len(matrix))
        x = matrix[start:stop]
        margins = model.predict(x, raw_score=True, num_threads=4)
        contributions = model.predict(x, pred_contrib=True, num_threads=4)
        if contributions.shape != (len(x), len(MODEL_FIELDS) + 1):
            raise ValueError("Unexpected LightGBM contribution width")
        delta = np.abs(contributions.sum(axis=1) - margins)
        if not np.all(delta < RAW_TOLERANCE):
            raise ValueError("Non-additive or non-finite contributions on Calibration")
        max_margin_error = max(max_margin_error, float(delta.max()))
        probabilities = np.exp(-np.logaddexp(0, -margins))
        drift = np.abs(probabilities - reference[start:stop])
        if not np.all(drift < TOLERANCE):
            raise ValueError("Uncalibrated probabilities differ from Kaggle")
        max_probability_error = max(max_probability_error, float(drift.max()))
        for i, response in enumerate(responses[start:stop]):
            error = verify_response(response["explanation"], contributions[i], margins[i])
            max_api_error = max(max_api_error, error)
        print(f"Calibration {stop}/{len(matrix)}")

    reasons = [item for r in responses for item in r["explanation"]["reasons"]]
    return {
        "split": "calibration",
        "calibration_rows": len(matrix),
        "model_inputs": len(MODEL_FIELDS),
        "margin_tolerance_exclusive": RAW_TOLERANCE,
        "max_margin_error": max_margin_error,
        "max_raw_probability_error_vs_kaggle": max_probability_error,
        "api_rows": len(responses),
        "max_api_breakdown_error": max_api_error,
        "matched_actions": summary["matched_actions"],
        "verified_positive_reasons": len(reasons),
        "anonymous_reasons": sum(item["code"] == "ANONYMOUS" for item in reasons),
    }


def reproduce(data_dir: Path, report_dir: Path) -> None:
    result = audit(data_dir)
    report = (
        "# Ngày 17 · Kiểm tra đóng góp LightGBM\n\n"
        f"Đã đối chiếu {result['calibration_rows']} giao dịch Calibration. "
        f"Sai số tuyệt đối lớn nhất khi cộng các đóng góp và giá trị nền là "
        f"{result['max_margin_error']:.12g}.\n\n"
        f"Đã kiểm tra {result['verified_positive_reasons']} đóng góp dương trên "
        f"{result['api_rows']} phản hồi API. Thứ tự lý do và các quyết định M4 đều khớp.\n"
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "reasons.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    (report_dir / "README.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    reproduce(args.data_dir, args.report_dir)
