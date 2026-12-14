"""Regression checks for features that must be independent of later transactions."""

import polars as pl
from polars.testing import assert_frame_equal

from fraud_detection.behavior import behavior_features
from fraud_detection.features_offline import velocity_features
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
