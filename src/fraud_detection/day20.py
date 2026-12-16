"""Replay the Day 9 GPU scores with simulated, delayed Calibration labels."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import polars as pl

from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.day10 import LOCK, PRED
from fraud_detection.delayed_labels import snapshot


def replay(source: Path, config: dict, as_of: datetime | None = None) -> dict:
    path = source / "calibration_predictions.parquet"
    if sha256(path) != PRED or sha256(source / "locked_params.json") != LOCK:
        raise ValueError("Expected the frozen version 14 Calibration predictions and model lock")
    times = pl.read_parquet(path, columns=["TransactionDT"])["TransactionDT"].to_numpy()

    def read_mature(n: int) -> pl.DataFrame:
        return pl.read_parquet(path, columns=["TransactionDT", "lightgbm", "isFraud"], n_rows=n)

    result = snapshot(times, read_mature, config, as_of)
    result["source"] = {"kaggle_version": 14, "predictions_sha256": PRED, "lock_sha256": LOCK}
    return result


def main():
    from fraud_detection.delay_report import plot, summary

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--day09-dir", type=Path, default=Path("artifacts/day-09-gpu"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-20"))
    parser.add_argument(
        "--as-of",
        type=datetime.fromisoformat,
        help="Simulated local time, e.g. 2000-05-21T02:54:02. Default: release of last label.",
    )
    args = parser.parse_args()
    report = replay(args.day09_dir, load_config(args.config), args.as_of)
    out = args.report_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    plot(report, out / "performance.png")
    markdown = summary(report)
    (out / "README.md").write_text(markdown, encoding="utf-8", newline="\n")
    print(markdown)


if __name__ == "__main__":
    main()
