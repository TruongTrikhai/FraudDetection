"""Verify Day 4 Calibration predictions and recompute all metrics."""

import argparse
from pathlib import Path

from fraud_detection.config import load_config
from fraud_detection.day04 import render_report
from fraud_detection.verification import verify

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-04"))
    args = parser.parse_args()
    print(render_report(verify(args.data_dir, args.report_dir, load_config(args.config))))
