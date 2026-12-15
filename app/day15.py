"""Verify Redis parity on a seeded sample with the entire chronological Train history."""

import argparse
import json
from pathlib import Path
from random import Random

import polars as pl

from app.day14 import TOLERANCE, compare, temporary_store
from app.feature_store import FEATURES, FeatureStore, connect
from fraud_detection.behavior import behavior_features
from fraud_detection.config import load_config
from fraud_detection.day02 import ensure_split, sha256
from fraud_detection.split import KEYS
from fraud_detection.uid import UID_FIELDS, with_uid

SAMPLE_SIZE = 1_000
RAW_FIELDS = [*KEYS, *UID_FIELDS, "TransactionAmt", "DeviceInfo", "ProductCD"]


def train_events(data_dir: Path, config: dict) -> pl.DataFrame:
    """Verify the split from keys only. Read just the raw history fields for Train."""
    merged = data_dir / "merged.parquet"
    if sha256(merged) != config["merged_sha256"]:
        raise ValueError("Unexpected merged.parquet SHA-256")
    index = ensure_split(config, pl.read_parquet(merged, columns=KEYS), data_dir)
    train = index.filter(pl.col("split") == "train").select(KEYS)
    events = pl.read_parquet(merged, columns=RAW_FIELDS, n_rows=train.height).sort(KEYS)
    if not events.select(KEYS).equals(train):
        raise ValueError("Expected the complete chronological Train prefix")
    return events


def replay(events: pl.DataFrame, store: FeatureStore, seed: int) -> dict:
    """Choose rows before scoring, but never discard their preceding transactions."""
    if events.height < SAMPLE_SIZE:
        raise ValueError("Insufficient history for a sample without replacement")
    events = events.select(RAW_FIELDS).sort(KEYS)
    positions = sorted(Random(seed).sample(range(events.height), SAMPLE_SIZE))
    offline = behavior_features(with_uid(events))
    online = store.process_batch(events).rechunk()
    if not events.select(KEYS).equals(offline.select(KEYS)) or len(FEATURES) != 58:
        raise ValueError("Expected all transaction keys and the 58 Day 7 features")

    sample = offline[positions]
    sample_error = compare(online[positions], sample)
    full_error = compare(online, offline)
    return {
        "seed": seed,
        "tolerance_exclusive": TOLERANCE,
        "features": len(FEATURES),
        "sample_rows": sample.height,
        "sample_cells": sample.height * len(FEATURES),
        "sample_nulls": sum(sample.select(FEATURES).null_count().row(0)),
        "sample_missing_uid": sample["is_missing_uid"].sum(),
        "sample_new_uid": sample["is_new_uid"].sum(),
        "sample_returning_uid": (sample["is_new_uid"] == 0).sum(),
        "sample_tied_seconds_rows": events["TransactionDT"].is_duplicated()[positions].sum(),
        "sample_max_abs_error": sample_error,
        "history_rows": events.height,
        "history_cells": events.height * len(FEATURES),
        "history_max_abs_error": full_error,
    }


def reproduce(data_dir: Path, report_dir: Path) -> None:
    config = load_config()
    events = train_events(data_dir, config)
    print(f"Replaying {events.height} Train transactions with seed {config['seed']}")
    with connect() as client, temporary_store(client) as store:
        result = replay(events, store, config["seed"])
        result["redis_version"] = client.info("server")["redis_version"]
    report = (
        "# Ngày 15 · Kiểm tra Redis và Polars trên Train\n\n"
        f"Lấy {result['sample_rows']} giao dịch không hoàn lại với seed {result['seed']}. "
        f"Đã so sánh {result['sample_cells']} giá trị thuộc {result['features']} đặc trưng, "
        f"gồm {result['sample_nulls']} giá trị null. "
        f"Sai số tuyệt đối lớn nhất của mẫu là {result['sample_max_abs_error']:.12g}.\n\n"
        f"Trên toàn bộ {result['history_rows']} giao dịch Train, "
        f"sai số tuyệt đối lớn nhất là {result['history_max_abs_error']:.12g}. "
        f"Cả hai phép kiểm tra đều đạt yêu cầu dưới {TOLERANCE:g}.\n"
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "parity.json").write_text(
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
