"""Regression checks for features that must be independent of later transactions."""

import polars as pl
from polars.testing import assert_frame_equal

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
