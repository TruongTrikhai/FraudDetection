"""Verify Day 4 Calibration predictions against the original data and recompute all metrics."""

import argparse
import json
import math
from pathlib import Path

import polars as pl

from fraud_detection.baselines import PREDICTION_KEYS
from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.day04 import evaluate_predictions, render_report
from fraud_detection.split import KEYS, temporal_split


def _compare(actual: dict, saved: dict) -> None:
    if actual.keys() != saved.keys():
        raise ValueError("Metric names differ")
    for key, value in actual.items():
        if isinstance(value, dict):
            _compare(value, saved[key])
        elif not math.isclose(value, saved[key], abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError(f"Metric mismatch for {key}")


def verify(data_dir: Path, report_dir: Path, config: dict) -> dict:
    summary = json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))
    merged = data_dir / "merged.parquet"
    path = report_dir / "calibration_predictions.parquet"
    if summary["evaluation_split"] != "calibration":
        raise ValueError("Expected Calibration results only")
    if not sha256(merged) == config["merged_sha256"] == summary["merged_sha256"]:
        raise ValueError("Wrong input data")
    if sha256(path) != summary["predictions_sha256"]:
        raise ValueError("Prediction file hash mismatch")
    if any(summary[key] != config[key] for key in ("baseline", "cost_matrix", "seed")):
        raise ValueError("Run settings differ from config")
    index = temporal_split(pl.read_parquet(merged, columns=KEYS), config)
    split_path = data_dir / "split_index.parquet"
    if sha256(split_path) != summary["index_sha256"] or not pl.read_parquet(split_path).equals(
        index
    ):
        raise ValueError("Split index mismatch")
    expected = index.filter(pl.col("split") == "calibration").select(KEYS)
    predictions = pl.read_parquet(path)
    if not predictions.select(KEYS).equals(expected):
        raise ValueError("The predictions must cover exactly the Calibration keys, in order")
    source = (
        pl.scan_parquet(merged)
        .filter(
            pl.col("TransactionDT").is_between(
                expected["TransactionDT"][0], expected["TransactionDT"][-1]
            )
        )
        .select(PREDICTION_KEYS)
        .sort(KEYS)
        .collect()
    )
    if not predictions.select(PREDICTION_KEYS).equals(source):
        raise ValueError("Calibration amounts or labels differ")
    if (
        summary["train_rows"] != (index["split"] == "train").sum()
        or summary["calibration_rows"] != source.height
        or summary["calibration_frauds"] != source["isFraud"].cast(pl.Int64).sum()
    ):
        raise ValueError("Run counts differ from split or labels")
    actual = evaluate_predictions(predictions, config)
    _compare(actual, summary["metrics"])
    return {**summary, "metrics": actual}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-04"))
    args = parser.parse_args()
    print(render_report(verify(args.data_dir, args.report_dir, load_config(args.config))))
