"""Day 8 time-leakage check and single-group LightGBM ablations on Calibration."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from fraud_detection.ablation import compare_variants, design, model_groups, score_variants
from fraud_detection.baselines import PREDICTION_KEYS, read_development
from fraud_detection.config import load_config
from fraud_detection.day02 import ensure_merged, ensure_split, sha256
from fraud_detection.leakage import HISTORY_INPUTS, audited_history
from fraud_detection.split import KEYS
from fraud_detection.verification import compare_metrics


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, obj: dict) -> None:
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


def _history(merged: Path, index: pl.DataFrame, seed: int) -> tuple[pl.DataFrame, dict]:
    end_train = index.filter(pl.col("split") == "train")["TransactionDT"].max()
    end_cal = index.filter(pl.col("split") == "calibration")["TransactionDT"].max()
    dev = pl.col("TransactionDT") <= end_cal
    raw = pl.scan_parquet(merged).filter(dev).select(HISTORY_INPUTS).sort(KEYS).collect()
    history, audit = audited_history(raw, end_train, seed)
    # When the Day 7 cache exists it is a cross-check, never a source of model inputs.
    previous = merged.parent / "features.parquet"
    if previous.is_file():
        saved = pl.scan_parquet(previous).filter(dev).collect()
        if history.schema != saved.schema or not history.equals(saved):
            raise ValueError("Development features disagree with Day 7")
    return history, audit


def verify_scores(saved: pl.DataFrame, replay: pl.DataFrame, metrics: dict) -> None:
    if saved.columns != replay.columns or not saved.select(PREDICTION_KEYS).equals(
        replay.select(PREDICTION_KEYS)
    ):
        raise ValueError("Expected the original Calibration rows, amounts and labels")
    for name in model_groups():
        actual = replay[name].to_numpy()
        recorded = saved[name].to_numpy()
        np.testing.assert_allclose(actual, recorded, rtol=1e-12, atol=1e-12)
        for threshold in (metrics[name]["threshold"], metrics["B2"]["threshold"]):
            np.testing.assert_array_equal(actual >= threshold, recorded >= threshold)


def reproduce(
    config: dict,
    data_dir: Path,
    input_dir: Path,
    report_dir: Path,
    *,
    verify_only: bool = False,
) -> dict:
    split_path = data_dir / "split_index.parquet"
    pred_path = report_dir / "calibration_predictions.parquet"
    plan_path = report_dir / "design.json"
    metrics_path = report_dir / "metrics.json"
    models = report_dir / "models"
    if verify_only:
        for path in (data_dir / "merged.parquet", split_path, pred_path, plan_path, metrics_path):
            if not path.is_file():
                raise FileNotFoundError(path)
    merged = ensure_merged(config, data_dir, input_dir)
    index = ensure_split(config, pl.read_parquet(merged, columns=KEYS), data_dir)
    history, audit = _history(merged, index, config["seed"])
    train, calibration = read_development(merged, index)
    plan = design(train)
    if verify_only:
        saved = _read(metrics_path)
        if saved["evaluation_split"] != "calibration" or _read(plan_path) != plan:
            raise ValueError("Wrong evaluation split or feature design")
        if sha256(pred_path) != saved["predictions_sha256"]:
            raise ValueError("Prediction file hash mismatch")
        for name in model_groups():
            if sha256(models / f"{name}.txt") != saved["model_sha256"][name]:
                raise ValueError(f"Model hash mismatch for {name}")
    else:
        models.mkdir(exist_ok=True, parents=True)
    scores = score_variants(
        train, calibration, history, plan, config, models, verify_only=verify_only
    )
    if verify_only:
        predictions = pl.read_parquet(pred_path)
        verify_scores(predictions, scores, saved["metrics"])
    else:
        predictions = scores
        predictions.write_parquet(pred_path, compression="zstd")
        _write(plan_path, plan)
    raw_count = len(plan["encoder"]["columns"])
    result = {
        "evaluation_split": "calibration",
        "train_rows": train.height,
        "calibration_rows": calibration.height,
        "calibration_frauds": int(calibration["isFraud"].cast(pl.Int64).sum()),
        "seed": config["seed"],
        "lightgbm": lgb.__version__,
        "n_jobs": config["baseline"]["n_jobs"],
        "cost_matrix": config["cost_matrix"],
        "bootstrap": config["bootstrap"],
        "audit": audit,
        "merged_sha256": config["merged_sha256"],
        "index_sha256": sha256(split_path),
        "design_sha256": sha256(plan_path),
        "predictions_sha256": sha256(pred_path),
        "model_sha256": {name: sha256(models / f"{name}.txt") for name in model_groups()},
        "metrics": compare_variants(predictions, config, raw_count),
    }
    if verify_only:
        compare_metrics(result, saved)
    else:
        _write(metrics_path, result)
        (report_dir / "README.md").write_text(render_report(result), encoding="utf-8", newline="\n")
    return result


def render_report(run: dict) -> str:
    a = run["audit"]
    metrics = run["metrics"]
    boot = run["bootstrap"]
    lines = [
        "# Ngày 8 · Đóng góp của từng nhóm đặc trưng",
        "",
        "## Kiểm tra thời gian",
        "",
        f"Cả {a['feature_count']} cột trên {a['past_rows']:,} dòng Train giữ nguyên khi bỏ "
        f"{a['future_rows']:,} giao dịch Calibration hoặc đổi dữ liệu sau giây {a['cutoff']:,} "
        "và xáo trộn thứ tự. Chưa chấm điểm Test.",
        "",
        "## So sánh trên Calibration",
        "",
        f"LightGBM {run['lightgbm']}, seed {run['seed']}. Huấn luyện riêng từng cấu hình "
        f"trên Train. Calibration gồm {run['calibration_rows']:,} giao dịch, "
        f"có {run['calibration_frauds']:,} ca gian lận.",
        "",
        "Từng cấu hình chọn một ngưỡng chung có tổng chi phí mô phỏng thấp nhất. "
        "Mức giảm bằng chi phí B2 trừ chi phí của cấu hình đang xét. Đơn vị USD.",
        "",
        "| Nhóm thêm vào | Số cột | Ngưỡng | PR-AUC | Recall | FPR | Chi phí | Mức giảm |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in metrics.items():
        lines.append(
            f"| {name} | {m['features']} | {m['threshold']:.8f} | {m['pr_auc']:.6f} | "
            f"{m['recall']:.2%} | {m['fpr']:.2%} | {m['cost']['total']:,.2f} | "
            f"{m['savings']:+,.2f} |"
        )
    lines += [
        "",
        "## Đối chiếu ngưỡng và độ bất định",
        "",
        f"Cột chi phí dùng chung ngưỡng B2 ({metrics['B2']['threshold']:.8f}). "
        "Hai cận áp dụng cho mức giảm ở bảng trên khi giữ ngưỡng riêng cố định.",
        "",
        "| Nhóm | Chi phí tại ngưỡng B2 | Cận dưới | Cận trên |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, m in metrics.items():
        if name != "B2":
            ci = m["savings_ci"]
            lines.append(
                f"| {name} | {m['cost_at_b2_threshold']:,.2f} | "
                f"{ci['low']:+,.2f} | {ci['high']:+,.2f} |"
            )
    lines += [
        "",
        f"Khoảng phân vị {boot['confidence']:.0%} dùng {boot['resamples']:,} mẫu cặp "
        f"theo khối {boot['block_seconds'] / 3600:g} giờ. "
        "Ngưỡng được chọn và đo trên cùng Calibration nên mức giảm có thể lạc quan. "
        "Khoảng này chưa tính bất định do chọn ngưỡng hoặc huấn luyện lại.",
        "",
        "Tệp design.json lưu bảng mã và nhóm cột. metrics.json chứa chỉ số và mã băm. "
        "Giữ riêng các mô hình và dự đoán.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-08"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    summary = reproduce(
        load_config(args.config),
        args.data_dir,
        args.input_dir,
        args.report_dir,
        verify_only=args.verify_only,
    )
    print(render_report(summary))


if __name__ == "__main__":
    main()
