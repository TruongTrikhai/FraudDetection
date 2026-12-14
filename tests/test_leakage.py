"""Regression checks for features that must be independent of later transactions."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fraud_detection.behavior import behavior_features
from fraud_detection.features_offline import velocity_features
from fraud_detection.leakage import audited_history
from fraud_detection.uid import with_uid


def test_uid_does_not_depend_on_future_rows_labels_or_input_order():
    data = pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [86399, 86400, 86400, 172800],
            "card1": [10, 10, 20, 10],
            "addr1": [None, 2, 2, 2],
            "D1": [0, 1, 1, 2],
            "isFraud": [1, 0, 0, 1],
        }
    )

    def past_keys(frame):
        return (
            with_uid(frame)
            .filter(pl.col("TransactionDT") <= 86400)
            .select("TransactionID", "uid")
            .sort("TransactionID")
        )

    expected = past_keys(data.head(3).drop("isFraud"))
    future = data.tail(1).with_columns(card1=99, addr1=4, D1=0)
    changed = pl.concat([data.head(3), future], how="vertical_relaxed")
    assert_frame_equal(past_keys(data), expected)
    assert_frame_equal(past_keys(changed.reverse().with_columns(isFraud=0)), expected)
    assert expected["uid"][0] is None


def test_velocity_is_independent_of_future_labels_current_amount_and_tie_order():
    frame = pl.DataFrame(
        {
            "TransactionID": [8, 3, 7, 4, 10, 1],
            "TransactionDT": [0, 10, 20, 20, 21, 40],
            "TransactionAmt": [10, 20, 30, 40, 50, 60],
            "uid": ["A"] * 6,
            "DeviceInfo": ["x", "y", "x", "x", "x", "y"],
            "isFraud": [0, 1, 0, 1, 0, 1],
            "split": ["train", "train", "calibration", "calibration", "test", "test"],
        }
    )
    earlier = frame.head(4).drop("isFraud", "split")
    expected = velocity_features(earlier)
    changed = frame.with_columns(
        pl.when(pl.col("TransactionDT") >= 20)
        .then(99999)
        .otherwise("TransactionAmt")
        .alias("TransactionAmt"),
        pl.when(pl.col("TransactionDT") > 20).then(pl.lit("B")).otherwise("uid").alias("uid"),
        pl.when(pl.col("TransactionDT") > 20)
        .then(pl.lit("z"))
        .otherwise("DeviceInfo")
        .alias("DeviceInfo"),
        isFraud=0,
    )
    for data in (frame, frame.reverse(), changed.reverse()):
        assert_frame_equal(velocity_features(data).head(4), expected)
    # History persists across a split. Neither transaction at t=20 sees its peer.
    assert expected["uid_amt_sum_1h"].to_list() == [0, 10, 30, 30]
    assert expected["device_amt_sum_1h"].to_list() == [0, 0, 10, 10]


def test_behavior_references_use_only_prior_seconds():
    frame = pl.DataFrame(
        {
            "TransactionID": [8, 3, 7, 4, 10, 1],
            "TransactionDT": [0, 10, 20, 20, 21, 40],
            "TransactionAmt": [10, 20, 30, 40, 50, 60],
            "uid": ["A"] * 6,
            "DeviceInfo": ["x", "y", "x", "x", "x", "y"],
            "ProductCD": ["P"] * 6,
            "isFraud": [0, 1, 0, 1, 0, 1],
            "split": ["train", "train", "calibration", "calibration", "test", "test"],
        }
    )
    expected = behavior_features(frame.head(4).drop("isFraud", "split"))
    changed = pl.concat(
        [
            frame.head(4),
            frame.tail(2).with_columns(
                pl.lit("B").alias("uid"),
                pl.lit("Z").alias("DeviceInfo"),
                pl.lit("Q").alias("ProductCD"),
                pl.lit(99999).cast(pl.Int64).alias("TransactionAmt"),
            ),
        ]
    ).with_columns(isFraud=0)
    for version in (frame, frame.reverse(), changed.reverse()):
        assert_frame_equal(behavior_features(version).head(4), expected)
    # Only the changed row's own numerator may change at the same second.
    peer = frame.with_columns(
        pl.when(pl.col("TransactionID") == 7)
        .then(2000)
        .otherwise("TransactionAmt")
        .alias("TransactionAmt")
    )
    unaffected = pl.col("TransactionID") != 7
    assert_frame_equal(
        behavior_features(peer).head(4).filter(unaffected), expected.filter(unaffected)
    )
    assert expected["product_mean_amt_all"].to_list() == [None, 10, 15, 15]


@pytest.fixture
def timeline():
    # Include tied seconds and histories on both sides of each window boundary.
    times = [0, 0, 1, 3599, 3600, 3601, 21600, 86400, 86400, 604800, 2592000, 2592001, 4000000]
    n = len(times)
    return pl.DataFrame(
        {
            "TransactionDT": times,
            "TransactionID": list(range(100, 100 + n)),
            "TransactionAmt": [i * 1.25 for i in range(n)],
            "card1": [1 if i % 3 else 2 for i in range(n)],
            "addr1": [None if i == 4 else 10 for i in range(n)],
            "D1": [t // 86400 for t in times],
            "DeviceInfo": [None if i == 5 else "d" for i in range(n)],
            "ProductCD": ["W" if i % 2 else "P" for i in range(n)],
            "isFraud": [i % 2 for i in range(n)],
        }
    ).with_columns(pl.col("DeviceInfo", "ProductCD").cast(pl.Categorical))


@pytest.mark.parametrize("cutoff", [0, 3599, 3600, 21600, 86400, 604800, 2592000])
def test_all_58_features_invariant_to_future_mutation_shuffle_and_removal(timeline, cutoff):
    full, audit = audited_history(timeline, cutoff, seed=42)
    assert audit["feature_count"] == 58
    assert audit["prefix_equal"] and audit["perturbed_future_equal"]
    assert audit["past_rows"] + audit["future_rows"] == timeline.height
    past = pl.col("TransactionDT") <= cutoff
    future = timeline.filter(~past).with_columns(
        card1=pl.lit(9, dtype=pl.Int64),
        addr1=pl.lit(4, dtype=pl.Int64),
        D1=pl.lit(0, dtype=pl.Int64),
        DeviceInfo=pl.lit("NEW").cast(pl.Categorical),
        ProductCD=pl.lit("NEW").cast(pl.Categorical),
        TransactionAmt=1e8,
    )
    changed = pl.concat([timeline.filter(past), future]).with_columns(isFraud=1)
    result = behavior_features(with_uid(changed.sample(fraction=1, shuffle=True, seed=19)))
    assert_frame_equal(full.filter(past), result.filter(past), check_exact=True)
    assert not full.filter(~past).equals(result.filter(~past))


def test_changing_all_labels_and_order_cannot_change_features(timeline):
    full = behavior_features(with_uid(timeline))
    changed = timeline.reverse().with_columns(isFraud=1 - pl.col("isFraud"))
    assert_frame_equal(full, behavior_features(with_uid(changed)), check_exact=True)
    assert_frame_equal(
        full, behavior_features(with_uid(timeline.drop("isFraud"))), check_exact=True
    )


def test_audit_detects_a_deliberate_future_dependency(timeline, monkeypatch):
    def leaky_features(frame):
        return behavior_features(frame).with_columns(leak=pl.lit(frame["TransactionAmt"].max()))

    monkeypatch.setattr("fraud_detection.leakage.behavior_features", leaky_features)
    with pytest.raises(AssertionError):
        audited_history(timeline, 3600, seed=42)


@pytest.mark.parametrize("cutoff", [-1, 4000000])
def test_audit_rejects_empty_comparisons(timeline, cutoff):
    with pytest.raises(ValueError, match="non-empty"):
        audited_history(timeline, cutoff, seed=42)
