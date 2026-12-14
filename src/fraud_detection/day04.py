"""Reproduce B0 and B1 on the locked chronological split."""

import argparse
import json
from pathlib import Path

import lightgbm
import polars as pl
import sklearn
import xgboost

from fraud_detection.baselines import MODELS, fit_predict, read_development
from fraud_detection.config import load_config
from fraud_detection.day02 import ensure_merged, ensure_split, sha256
from fraud_detection.evaluate import evaluate
from fraud_detection.split import KEYS


def evaluate_predictions(predictions: pl.DataFrame, config: dict) -> dict:
    settings = config["baseline"]
    return {
        name: evaluate(
            predictions["isFraud"],
            predictions[name],
            predictions["TransactionAmt"],
            config["cost_matrix"],
            threshold=settings["threshold"],
            max_fpr=settings["max_fpr"],
        )
        for name in MODELS
    }


def render_report(summary: dict) -> str:
    settings = summary["baseline"]
    metrics = summary["metrics"]
    lines = [
        "# Ngày 4 · Hai mô hình cơ sở trên Calibration",
        "",
        f"Huấn luyện trên {summary['train_rows']:,} dòng Train. "
        f"Đánh giá trên {summary['calibration_rows']:,} dòng Calibration, "
        f"gồm {summary['calibration_frauds']:,} giao dịch gian lận. "
        "Chưa dự đoán hoặc đánh giá trên Test.",
        "",
        f"Hai mô hình dùng cùng {summary['features']} đặc trưng gốc. "
        f"Bảng mã của {summary['encoded_columns']} cột chữ chỉ học từ Train. "
        "Giá trị thiếu và mã mới được chuyển thành NaN. "
        "Không dùng ID, UID hoặc nhãn làm đặc trưng.",
        "",
        "## Khả năng xếp hạng và chất lượng xác suất",
        "",
        f"| Mô hình | PR-AUC | AP | Brier | Recall khi FPR ≤ {settings['max_fpr']:.2%} | "
        "FPR tại điểm đó |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code, name in MODELS.items():
        m = metrics[code]
        lines.append(
            f"| {code} · {name} | {m['pr_auc']:.6f} | {m['average_precision']:.6f} | "
            f"{m['brier']:.6f} | {m['recall_at_fpr']:.4%} | {m['achieved_fpr']:.4%} |"
        )
    lines += [
        "",
        "PR-AUC dùng quy tắc hình thang. AP là Average Precision. "
        "Điểm trên đường ROC chỉ dùng để so sánh recall. Không dùng điểm đó để tính chi phí.",
        "",
        f"## Quyết định chặn khi xác suất ≥ {settings['threshold']:g}",
        "",
        "| Mô hình | TP | FP | FN | TN | Recall | FPR | Chặn nhầm (USD) | Bỏ sót (USD) | "
        "Tổng (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code, name in MODELS.items():
        m = metrics[code]
        costs = m["cost"]
        lines.append(
            f"| {code} · {name} | {m['tp']:,} | {m['fp']:,} | {m['fn']:,} | {m['tn']:,} | "
            f"{m['recall']:.4%} | {m['fpr']:.4%} | {costs['fp']:,.2f} | {costs['fn']:,.2f} "
            f"| {costs['total']:,.2f} |"
        )
    delta = metrics["B1"]["cost"]["total"] - metrics["B0"]["cost"]["total"]
    lines += [
        "",
        f"Chênh lệch tổng thiệt hại mô phỏng (B1 trừ B0) là **{delta:+,.2f} USD**. "
        "Chi phí theo giả định trong config.yaml. Chưa tối ưu ngưỡng, chưa hiệu chỉnh xác suất.",
        "",
        "## Kiểm tra lại",
        "",
        "Dùng `make reproduce` để huấn luyện lại. Dùng `src/evaluate.py` với "
        "bảng dự đoán đã lưu để kiểm tra các phép đo mà không huấn luyện.",
        "",
        f"- SHA-256 của bảng phân tập là `{summary['index_sha256']}`.",
        f"- SHA-256 của bảng dự đoán là `{summary['predictions_sha256']}`.",
        "",
    ]
    return "\n".join(lines)


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reproduce(config: dict, data_dir: Path, input_dir: Path, report_dir: Path) -> dict:
    merged = ensure_merged(config, data_dir, input_dir)
    index = ensure_split(config, pl.read_parquet(merged, columns=KEYS), data_dir)
    train, calibration = read_development(merged, index)
    predictions, encoder = fit_predict(train, calibration, config, report_dir)
    metrics = evaluate_predictions(predictions, config)
    pred_file = report_dir / "calibration_predictions.parquet"
    predictions.write_parquet(pred_file, compression="zstd")
    _write_json(report_dir / "features.json", encoder)
    summary = {
        "evaluation_split": "calibration",
        "seed": config["seed"],
        "baseline": config["baseline"],
        "cost_matrix": config["cost_matrix"],
        "versions": {
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "train_rows": train.height,
        "calibration_rows": calibration.height,
        "calibration_frauds": int(calibration["isFraud"].cast(pl.Int64).sum()),
        "features": len(encoder["columns"]),
        "encoded_columns": len(encoder["categories"]),
        "merged_sha256": config["merged_sha256"],
        "index_sha256": sha256(data_dir / "split_index.parquet"),
        "predictions_sha256": sha256(pred_file),
        "metrics": metrics,
    }
    _write_json(report_dir / "metrics.json", summary)
    (report_dir / "README.md").write_text(render_report(summary), encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-04"))
    args = parser.parse_args()
    result = reproduce(load_config(args.config), args.data_dir, args.input_dir, args.report_dir)
    print(render_report(result))


if __name__ == "__main__":
    main()
