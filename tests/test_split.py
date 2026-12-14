from datetime import datetime, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fraud_detection.config import load_config
from fraud_detection.split import temporal_split, validate_split


def transactions(times):
    return pl.DataFrame({"TransactionID": list(range(len(times))), "TransactionDT": times})


def test_exact_cut_and_simulated_seconds():
    data = transactions([86400 + i for i in range(10)])
    index = temporal_split(data.reverse(), load_config())
    assert index["split"].to_list() == ["train"] * 7 + ["calibration"] + ["test"] * 2
    assert index["TransactionID"].to_list() == list(range(10))
    assert index["simulated_at"][0] == datetime(2000, 1, 2)
    assert index["simulated_at"][-1] - index["simulated_at"][0] == timedelta(seconds=9)


def test_equal_times_stay_together_even_at_both_cutoffs():
    data = transactions([1] * 13 + [2, 2] + [3, 3] + [4, 4, 4])
    index = temporal_split(data, load_config())
    # Both targets fall halfway through a group, so the earlier cut wins each tie.
    assert index["split"].to_list() == ["train"] * 13 + ["calibration"] * 2 + ["test"] * 5
    groups = index.partition_by("split", maintain_order=True)
    assert groups[0]["TransactionDT"].max() < groups[1]["TransactionDT"].min()
    assert groups[1]["TransactionDT"].max() < groups[2]["TransactionDT"].min()
    assert index.group_by("TransactionDT").agg(pl.col("split").n_unique())["split"].max() == 1


def test_assignment_ignores_labels_and_source_order():
    data = transactions([10, 10, 11, 12, 20, 25, 25, 31, 31, 31])
    before = temporal_split(data.with_columns(isFraud=0), load_config())
    after = temporal_split(data.reverse().with_columns(isFraud=1), load_config())
    assert_frame_equal(before, after)
    assert "isFraud" not in after.columns


def test_three_distinct_times_and_custom_ratios():
    config = load_config()
    config["split"] = {"train": 0.5, "calibration": 0.25, "test": 0.25}
    index = temporal_split(transactions(range(8)), config)
    assert index["split"].to_list() == ["train"] * 4 + ["calibration"] * 2 + ["test"] * 2
    skewed = temporal_split(transactions([1, 2] + [3] * 100), config)
    assert skewed["split"].to_list() == ["train", "calibration"] + ["test"] * 100


@pytest.mark.parametrize("times", [[1, 1, 2], [None, 1, 2, 3], [1.0, 2.0, 3.0]])
def test_invalid_times(times):
    with pytest.raises(ValueError, match="timestamps|TransactionDT"):
        temporal_split(transactions(times), load_config())


@pytest.mark.parametrize("ids", [[1, 1, 2], [1, None, 2]])
def test_invalid_ids(ids):
    with pytest.raises(ValueError, match="TransactionID"):
        temporal_split(
            transactions([1, 2, 3]).with_columns(TransactionID=pl.Series(ids)), load_config()
        )


def test_validate_split_rejects_crossing_a_timestamp():
    index = transactions([1, 2, 2, 3]).with_columns(
        split=pl.Series(["train", "train", "calibration", "test"])
    )
    with pytest.raises(ValueError, match="Overlapping"):
        validate_split(index, 4)
