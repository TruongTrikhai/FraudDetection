import json

import polars as pl
import pytest

from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.day03 import reproduce
from fraud_detection.uid import with_uid
from fraud_detection.uid_quality import audit_uids


def test_uid_uses_integer_day_before_subtracting_d1():
    frame = pl.DataFrame(
        {
            "TransactionDT": [86399, 86400, 86401, 172800, 0],
            "card1": [12.0, 12.0, 12.0, 1.0, 12.0],
            "addr1": [3, 3, 3, 23, 3],
            "D1": [0.0, 1.0, 0.0, 2.0, 30.0],
        }
    )
    assert with_uid(frame)["uid"].to_list() == ["12|3|0", "12|3|0", "12|3|1", "1|23|0", "12|3|-30"]


@pytest.mark.parametrize("field", ["card1", "addr1", "D1"])
def test_missing_components_are_never_encoded_as_a_shared_key(field):
    frame = pl.DataFrame({"TransactionDT": [1, 2], "card1": [1, 1], "addr1": [2, 2], "D1": [0, 0]})
    for missing in (None, float("nan")):
        result = with_uid(frame.with_columns(pl.lit(missing).alias(field)))
        assert result["uid"].to_list() == [None, None]


@pytest.mark.parametrize("bad", [0.5, float("inf"), "123"])
def test_no_silent_truncation(bad):
    frame = pl.DataFrame({"TransactionDT": [1], "card1": [1], "addr1": [2], "D1": [bad]})
    with pytest.raises(ValueError, match="D1"):
        with_uid(frame)


@pytest.fixture
def sample():
    return pl.DataFrame(
        {
            "TransactionID": range(10),
            "TransactionDT": range(10),
            "split": ["train"] * 7 + ["calibration"] + ["test"] * 2,
            "card1": [10, 10, 10, 20, 20, 30, 40, 10, 30, 30],
            "addr1": [1, 1, 1, 2, 2, None, 4, 1, 7, 7],
            "D1": [0] * 10,
            "card2": [1.0, None, 2.0, float("nan"), 3.0, None, 3.0, 2.0, 4.0, 5.0],
            "card3": [7] * 10,
            "card4": ["A", "B"] + ["A"] * 8,
            "card5": [None] * 10,
            "card6": ["C"] * 10,
            "addr2": [1, 1, 1, 2, 9, 4, 4, 1, 1, 1],
        }
    )


def test_count_each_uid_once_and_ignore_unobserved_attributes(sample):
    summary = audit_uids(with_uid(sample))
    s = summary["development"]
    assert (s["transactions"], s["linked"], s["uids"], s["repeated_uids"]) == (8, 7, 3, 2)
    assert summary["calibration_transactions_seen_in_train"] == 1
    assert s["fields"]["card2"]["comparable"] == 1
    assert s["fields"]["card2"]["conflicts"] == s["fields"]["card4"]["conflicts"] == 1
    assert s["fields"]["card5"]["share_of_comparable"] is None
    assert s["fields"]["addr2"]["conflicts"] == 1
    assert s["conflicting_uids"] == 2
    assert s["conflict_rate_repeated"] == 1
    assert s["conflict_rate"] == pytest.approx(2 / 3)
    assert s["transactions_in_conflicting_uids"] == 6
    assert [b["uids"] for b in s["histogram"]] == [1, 1, 1, 0, 0, 0, 0]
    assert sum(b["transactions"] for b in s["histogram"]) == 7
    assert summary["calibration"]["conflict_rate_repeated"] is None


def test_no_valid_uid_means_no_group_or_conflict_rate(sample):
    s = audit_uids(with_uid(sample.with_columns(addr1=None)))["development"]
    assert s["uids"] == s["linked"] == 0
    assert s["conflict_rate"] is None


def test_test_slice_cannot_change_development_statistics(sample):
    development = sample.filter(pl.col("split") != "test")
    # Force Test to reuse an existing UID with contradictory attributes.
    future = sample.filter(pl.col("split") == "test").with_columns(card1=20, addr1=2, card3=99)
    changed = pl.concat([development, future], how="vertical_relaxed")
    assert audit_uids(with_uid(changed)) == audit_uids(with_uid(development))


def test_reproduce_keeps_keys_aligned_and_detects_wrong_split(tmp_path, sample):
    merged = tmp_path / "merged.parquet"
    sample.drop("split").reverse().write_parquet(merged)
    config = load_config()
    config["merged_sha256"] = sha256(merged)
    report = tmp_path / "reports"
    result = reproduce(config, tmp_path, tmp_path, report)
    assert json.loads((report / "uid_quality.json").read_text(encoding="utf-8")) == result
    saved = pl.read_parquet(tmp_path / "uid_index.parquet")
    assert saved.equals(with_uid(sample).select("TransactionDT", "TransactionID", "uid"))
    assert result == reproduce(config, tmp_path, tmp_path, report)
    index = tmp_path / "split_index.parquet"
    pl.read_parquet(index).reverse().write_parquet(index)
    with pytest.raises(ValueError, match="split_index"):
        reproduce(config, tmp_path, tmp_path, report)
