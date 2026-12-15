"""Replay a chronological prefix of Train on local Redis and compare with Day 7."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import polars as pl
from polars.testing import assert_frame_equal
from redis import Redis

from app.feature_store import FEATURES, FeatureStore, connect
from fraud_detection.behavior import behavior_features
from fraud_detection.split import KEYS
from fraud_detection.uid import UID_FIELDS, with_uid

ROWS = 4096
TOLERANCE = 1e-6


@contextmanager
def temporary_store(client: Redis) -> Iterator[FeatureStore]:
    """Isolate each replay and remove only its own keys, even on failure."""
    store = FeatureStore(client, namespace=f"fraud:check:{uuid4().hex}")
    try:
        yield store
    finally:
        cursor = 0
        while True:
            cursor, keys = client.scan(cursor, match=f"{store.namespace}:*", count=1024)
            if keys:
                client.unlink(*keys)
            if not cursor:
                break


def train_prefix(data_dir: Path) -> pl.DataFrame:
    index = pl.read_parquet(data_dir / "split_index.parquet", columns=[*KEYS, "split"], n_rows=ROWS)
    if index.height != ROWS or index["split"].unique().to_list() != ["train"]:
        raise ValueError("Expected a complete Train prefix")
    events = pl.read_parquet(
        data_dir / "merged.parquet",
        columns=[*KEYS, *UID_FIELDS, "TransactionAmt", "DeviceInfo", "ProductCD"],
        n_rows=ROWS,
    ).sort(KEYS)
    if not events.select(KEYS).equals(index.select(KEYS)):
        raise ValueError("Event keys do not match the chronological Train prefix")
    return events


def compare(online: pl.DataFrame, offline: pl.DataFrame) -> float:
    """Check keys, dtypes, null positions and integer values before decimal errors."""
    assert_frame_equal(online, offline, rel_tol=0, abs_tol=TOLERANCE)
    floats = [name for name in FEATURES if offline.schema[name].is_float()]
    for frame in (online, offline):
        if not all(frame.select(pl.col(floats).is_finite().all()).row(0)):
            raise ValueError("Non-finite feature value")
    error = max((online[c] - offline[c]).abs().max() or 0.0 for c in floats)
    if not error < TOLERANCE:
        raise ValueError("Feature difference reached the absolute tolerance")
    return error


def reproduce(data_dir: Path, report_dir: Path) -> None:
    events = train_prefix(data_dir)
    offline = behavior_features(with_uid(events))
    with connect() as client, temporary_store(client) as store:
        version = client.info("server")["redis_version"]
        online = store.process_batch(events)
    error = compare(online, offline)
    report = (
        "# Ngày 14 · Đối chiếu Redis với Polars\n\n"
        f"Redis {version} xử lý {events.height} giao dịch đầu Train theo thời gian. "
        f"Đối chiếu {len(FEATURES)} đặc trưng mỗi dòng với hàm ngoại tuyến Ngày 7. "
        "Khóa, kiểu dữ liệu, các vị trí null và giá trị nguyên đều khớp. "
        f"Sai số tuyệt đối lớn nhất là {error:.12g} (yêu cầu dưới {TOLERANCE:g}).\n"
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "README.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    reproduce(args.data_dir, args.report_dir)
