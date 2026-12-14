"""Select the fixed B2 policy on verified Calibration scores and bootstrap paired costs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from fraud_detection import day04
from fraud_detection.bootstrap import paired_block_bootstrap
from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.evaluate import action_costs, evaluate
from fraud_detection.threshold import select_threshold, threshold_curve
from fraud_detection.verification import compare_metrics, verify


def analyze(
    predictions: pl.DataFrame, config: dict, b1: dict
) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    y = predictions["isFraud"]
    a = predictions["TransactionAmt"]
    scores = predictions["B1"].to_numpy()
    cm = config["cost_matrix"]
    curve = threshold_curve(y, scores, a, cm)
    threshold = select_threshold(curve)
    b2 = evaluate(y, scores, a, cm, threshold=threshold, max_fpr=config["baseline"]["max_fpr"])
    approve, block = action_costs(y, a, cm)
    losses = []
    for m in (b1, b2):
        loss = np.where(scores >= m["threshold"], block, approve)
        if not math.isclose(loss.sum(), m["cost"]["total"], abs_tol=1e-8):
            raise ValueError("Per-row losses do not reproduce reported cost")
        losses.append(loss)
    if not math.isclose(curve["cost"].min(), b2["cost"]["total"], abs_tol=1e-8):
        raise ValueError("B2 cost does not reproduce the minimum")
    boot, draws = paired_block_bootstrap(
        predictions["TransactionDT"], *losses, seed=config["seed"], **config["bootstrap"]
    )
    result = {
        "evaluation_split": "calibration",
        "rows": predictions.height,
        "frauds": int(y.cast(pl.Int64).sum()),
        "decision_sets": curve.height,
        "metrics": {"B1": b1, "B2": b2},
        "savings": b1["cost"]["total"] - b2["cost"]["total"],
        "bootstrap": boot,
    }
    return result, curve, draws


def render_report(result: dict) -> str:
    metrics = result["metrics"]
    boot = result["bootstrap"]
    lines = [
        "# Ngày 5 · Ngưỡng B2 và block bootstrap",
        "",
        f"Calibration gồm {result['rows']:,} giao dịch, có {result['frauds']:,} ca gian lận. "
        "B1 và B2 dùng chung xác suất LightGBM. Chưa đánh giá trên Test.",
        "",
        f"Đã xét {result['decision_sets']:,} cách chặn theo một ngưỡng cố định. "
        "Chặn khi xác suất bằng hoặc vượt ngưỡng. Dùng ngưỡng đầy đủ trong `policy.json`.",
        "",
        "| Mô hình | Ngưỡng | TP | FP | FN | TN | Recall | FPR | Tổng chi phí (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, m in metrics.items():
        lines.append(
            f"| {key} | {m['threshold']:.10g} | {m['tp']:,} | {m['fp']:,} | {m['fn']:,} | "
            f"{m['tn']:,} | {m['recall']:.2%} | {m['fpr']:.3%} | {m['cost']['total']:,.2f} |"
        )
    lines += [
        "",
        f"## Khoảng tin cậy {boot['confidence']:.0%} cho chi phí mô phỏng (USD)",
        "",
        f"Dùng {boot['blocks']} khối dài {boot['block_seconds'] / 3600:g} giờ, "
        f"giữ cả khối cuối gồm {boot['last_block_rows']:,} giao dịch. "
        f"Lấy mẫu cặp {boot['resamples']:,} lần, seed {boot['seed']}. "
        "Quy đổi mỗi mẫu về số giao dịch ban đầu.",
        "",
        "| Chỉ số | Ước lượng | Cận dưới | Cận trên |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, name, point in (
        ("B1", "reference", metrics["B1"]["cost"]["total"]),
        ("B2", "candidate", metrics["B2"]["cost"]["total"]),
        ("B1 trừ B2", "savings", result["savings"]),
    ):
        ci = boot["intervals"][name]
        lines.append(f"| {label} | {point:,.2f} | {ci['low']:,.2f} | {ci['high']:,.2f} |")
    lines += [
        "",
        "Ngưỡng B2 được chọn và đo trên cùng Calibration. Khoảng phân vị giữ ngưỡng cố định, "
        "chưa tính bất định do chọn ngưỡng hoặc thay đổi theo thời gian. "
        "Mức chênh lệch có thể lạc quan khi áp dụng cho giai đoạn tiếp theo.",
        "",
        f"- SHA-256 của bảng dự đoán đầu vào là `{result['policy']['predictions_sha256']}`.",
        "- Dùng `make reproduce` để chạy lại từ đầu.",
        "",
    ]
    return "\n".join(lines)


def reproduce(
    config: dict,
    data_dir: Path,
    input_dir: Path,
    report_dir: Path,
    baseline_dir: Path | None = None,
    *,
    verify_only: bool = False,
) -> dict:
    if baseline_dir is None:
        baseline_dir = report_dir / "day-04"
        if not verify_only:
            day04.reproduce(config, data_dir, input_dir, baseline_dir)
    elif baseline_dir.resolve() == report_dir.resolve():
        raise ValueError("Keep Day 4 inputs and Day 5 outputs separate")

    source = verify(data_dir, baseline_dir, config)
    pred = pl.read_parquet(baseline_dir / "calibration_predictions.parquet")
    result, curve, draws = analyze(pred, config, source["metrics"]["B1"])
    policy = {
        "name": "B2",
        "source_model": "B1",
        "selected_on": "calibration",
        "operator": ">=",
        "threshold": result["metrics"]["B2"]["threshold"],
        "cost_matrix": config["cost_matrix"],
        "predictions_sha256": source["predictions_sha256"],
        "index_sha256": source["index_sha256"],
        "model_sha256": sha256(baseline_dir / "B1.txt"),
        "features_sha256": sha256(baseline_dir / "features.json"),
    }
    result["policy"] = policy
    if not verify_only:
        report_dir.mkdir(exist_ok=True, parents=True)
    for name, frame in (("threshold_curve", curve), ("bootstrap", draws)):
        path = report_dir / f"{name}.parquet"
        if verify_only:
            assert_frame_equal(frame, pl.read_parquet(path), rel_tol=1e-12, abs_tol=1e-9)
        else:
            frame.write_parquet(path, compression="zstd")
    for name, value in (("policy", policy), ("metrics", result)):
        path = report_dir / f"{name}.json"
        if verify_only:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if name == "policy" and value != saved:
                raise ValueError("Saved policy differs from the selected B2 policy")
            compare_metrics(value, saved)
        else:
            path.write_text(
                json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
            )
    if not verify_only:
        (report_dir / "README.md").write_text(render_report(result), encoding="utf-8", newline="\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-05"))
    parser.add_argument("--baseline-dir", type=Path, help="Reuse an existing Day 4 run")
    parser.add_argument(
        "--verify-only", action="store_true", help="Recompute and check saved results"
    )
    args = parser.parse_args()
    result = reproduce(
        load_config(args.config),
        args.data_dir,
        args.input_dir,
        args.report_dir,
        args.baseline_dir,
        verify_only=args.verify_only,
    )
    print(render_report(result))


if __name__ == "__main__":
    main()
