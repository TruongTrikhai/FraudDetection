"""Compare fixed and transaction-dependent thresholds on forward Calibration scores."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from app.decision_engine import decide, dynamic_threshold
from fraud_detection import day10
from fraud_detection.calibration_gpu import GPUCalibrator
from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.decision_eval import compare_policies, forward_platt
from fraud_detection.decision_report import plot_decisions, report

# SHA-256 of the chronological Platt column in private Kaggle output v16.
# Quantization tolerates different libm implementations. Decisions use full precision.
PLATT_V16 = "bc28ec9a13be8d5fbb69922da57a453418c666996ba810d81908e9e87ac9ced6"


def evaluate(data, config, *, trainer=None, saved=None):
    p, fold, models = forward_platt(data, trainer=trainer, saved=saved)
    held_out = fold > 0
    digest = hashlib.sha256(np.rint(p[held_out] * 1e10).astype("<i8").tobytes()).hexdigest()
    if digest != PLATT_V16:
        raise ValueError("Forward probabilities differ from Kaggle version 16")
    cm = config["cost_matrix"]
    amount = data["TransactionAmt"].to_numpy()
    thresholds = dynamic_threshold(amount, cm)
    raw = data["lightgbm"].to_numpy()
    result = {
        "source": {"v14_rows": day10.ROWS, "v14_scores": day10.SCORES, "v16_platt": digest},
        "evaluation_split": "calibration_forward",
        "cost_matrix": cm,
        "calibration_rows": len(data),
        "warmup_rows": int((~held_out).sum()),
        "evaluated_rows": int(held_out.sum()),
        "evaluated_frauds": int(data["isFraud"].to_numpy()[held_out].sum()),
        "platt_models": models,
        "threshold_examples": {str(a): float(dynamic_threshold(a, cm)) for a in (10, 2000)},
        "threshold_range": [float(thresholds.min()), float(thresholds.max())],
    }
    decisions = (
        data.filter(held_out)
        .rename({"lightgbm": "raw"})
        .with_columns(
            pl.Series("fold", fold[held_out]),
            pl.Series("platt", p[held_out]),
            pl.Series("m3_threshold", thresholds[held_out]),
        )
    )
    for name, scores in (("platt", p), ("raw", raw)):
        blocks = decide(scores, amount, cm) == "BLOCK"
        metrics, columns = compare_policies(data, scores, fold, blocks, config)
        result[name] = metrics
        decisions = decisions.with_columns(
            pl.Series(f"{name}_{key}", values)
            for key, values in zip(
                ("m2_block", "m3_block", "m2_loss", "m3_loss"), columns, strict=True
            )
        )
    return result, decisions


def run(data, config, out, *, trainer=None):
    manifest = out / "metrics.json"
    table = out / "decisions.parquet"
    plot = out / "decisions.png"
    if trainer is None:
        saved = day10._read(manifest)
        for path in (table, plot):
            if sha256(path) != saved["sha256"][path.name]:
                raise ValueError(f"Hash mismatch for {path.name}")
        result, decisions = evaluate(data, config, saved=saved["platt_models"])
        assert_frame_equal(decisions, pl.read_parquet(table), abs_tol=1e-12, rel_tol=0)
        result["fit_device"] = saved["fit_device"]
    else:
        out.mkdir(parents=True, exist_ok=True)
        result, decisions = evaluate(data, config, trainer=trainer)
        result["fit_device"] = trainer.device
        decisions.write_parquet(table, compression="zstd")
        amounts = np.geomspace(1, 5000, 300)
        plot_decisions(result, plot, amounts, dynamic_threshold(amounts, config["cost_matrix"]))
    result["sha256"] = {p.name: sha256(p) for p in (table, plot)}
    if trainer is None:
        if not day10._matches(result, saved):
            raise ValueError("Decision metrics mismatch")
    else:
        day10._write(manifest, result)
        (out / "README.md").write_text(report(result), encoding="utf-8", newline="\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--day09-dir", type=Path, default=Path("artifacts/day-09-gpu"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-11"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    data = day10.load_calibration(args.day09_dir, config, args.data_dir, args.input_dir)
    trainer = None if args.verify_only else GPUCalibrator()
    if trainer:
        print("Platt GPU", trainer.device, flush=True)
    print(report(run(data, config, args.report_dir, trainer=trainer)))


if __name__ == "__main__":
    main()
