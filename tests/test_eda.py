import json

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fraud_detection.config import load_config
from fraud_detection.day02 import reproduce, sha256
from fraud_detection.eda import summarize, total_variation
from fraud_detection.ingest import build_parquet
from fraud_detection.split import temporal_split


@pytest.fixture
def transactions():
    return pl.DataFrame(
        {
            "TransactionID": list(range(20)),
            "TransactionDT": list(range(20)),
            "isFraud": [0, 1] * 10,
            "TransactionAmt": [float(i) for i in range(20)],
            "DeviceInfo": [None] * 14 + ["Phone"] * 6,
            "DeviceType": [None] * 14 + ["mobile", None] + ["desktop"] * 4,
            "ProductCD": ["W"] * 14 + ["W", "C"] + ["C"] * 4,
            "card4": ["A"] * 20,
        }
    )


def test_descriptive_metrics_include_nulls_and_new_categories(transactions):
    index = temporal_split(transactions, load_config())
    train, calibration, test = summarize(transactions.reverse(), index, min_frauds=1)
    assert [s["rows"] for s in (train, calibration, test)] == [14, 2, 4]
    assert [s["frauds"] for s in (train, calibration, test)] == [7, 1, 2]
    assert calibration["fraud_rate"] == 0.5
    assert calibration["device_missing_rate_delta_pp"] == -100
    assert calibration["amount_median"] == 14.5
    assert calibration["amount_p95"] == pytest.approx(14.95)
    assert calibration["tv_vs_train"] == {"ProductCD": 0.5, "card4": 0, "DeviceType": 0.5}
    assert test["tv_vs_train"]["DeviceType"] == 1
    assert total_variation({"W": 0.7, "C": 0.3}, {"W": 1}) == pytest.approx(0.3)


def test_minimum_is_checked_after_splitting(transactions):
    index = temporal_split(transactions, load_config())
    with pytest.raises(ValueError, match="calibration: 1 frauds"):
        summarize(transactions, index, min_frauds=2)
    for label in (0, 1):
        with pytest.raises(ValueError, match="test:"):
            changed = transactions.with_columns(
                pl.when(pl.col("TransactionDT") >= 16)
                .then(label)
                .otherwise("isFraud")
                .alias("isFraud")
            )
            summarize(changed, index, min_frauds=1)


def test_mismatched_index_cannot_silently_drop_rows(transactions):
    index = temporal_split(transactions, load_config())
    shifted = transactions.with_columns(pl.col("TransactionID") + 1)
    with pytest.raises(ValueError, match="matching binary"):
        summarize(shifted, index, min_frauds=1)


def test_reproduce_writes_reusable_index_and_refuses_different_data(transactions, tmp_path):
    data, report, raw = tmp_path / "data", tmp_path / "report", tmp_path / "raw"
    data.mkdir()
    source = data / "merged.parquet"
    transactions.reverse().write_parquet(source)
    config = load_config()
    config.update(merged_sha256=sha256(source), min_frauds_per_split=1)
    summary = reproduce(config, data, raw, report)
    assert json.loads((report / "eda.json").read_text(encoding="utf-8")) == summary
    assert "giả lập" in (report / "README.md").read_text(encoding="utf-8")
    index = data / "split_index.parquet"
    assert_frame_equal(pl.read_parquet(index), temporal_split(transactions, config))
    assert summary["index_sha256"] == sha256(index)
    assert summary == reproduce(config, data, raw, report)
    source.write_bytes(b"wrong input")
    with pytest.raises(ValueError, match="SHA-256"):
        reproduce(config, data, raw, report)
    assert sha256(index) == summary["index_sha256"]


def test_fresh_session_rebuilds_day_one_from_csv(transactions, tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    transactions.drop("DeviceType", "DeviceInfo").write_csv(raw / "train_transaction.csv")
    transactions.select("TransactionID", "DeviceType", "DeviceInfo").write_csv(
        raw / "train_identity.csv"
    )
    expected = build_parquet(raw, tmp_path / "reference.parquet")
    config = load_config()
    config.update(merged_sha256=expected, min_frauds_per_split=1)
    summary = reproduce(config, tmp_path / "interim", raw, tmp_path / "out")
    assert summary["merged_sha256"] == expected
    assert [s["frauds"] for s in summary["slices"]] == [7, 1, 2]
