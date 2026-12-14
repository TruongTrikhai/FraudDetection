import math
import random

import polars as pl
import pytest

from fraud_detection.features_offline import ENTITIES, WINDOWS, velocity_features


def transactions(times, amounts, uids, devices):
    return pl.DataFrame(
        {
            "TransactionID": list(range(len(times))),
            "TransactionDT": times,
            "TransactionAmt": amounts,
            "uid": uids,
            "DeviceInfo": devices,
        }
    )


@pytest.mark.parametrize(
    ("label", "width"), [("1h", 3600), ("6h", 21600), ("24h", 86400), ("7d", 604800)]
)
def test_window_includes_lower_boundary_excludes_entire_current_second(label, width):
    frame = transactions(
        [0, 1, 1, 2, width + 1, width + 1, width + 2],
        [500, 10, 20, 40, 100, 200, 1],
        ["a"] * 7,
        ["d"] * 7,
    )
    out = velocity_features(frame.reverse())
    for _, prefix, gap in ENTITIES:
        count = out[f"{prefix}_txn_count_{label}"]
        amount = out[f"{prefix}_amt_sum_{label}"]
        assert count.to_list() == [0, 1, 1, 3, 3, 3, 3]
        assert amount.to_list() == [0, 500, 500, 530, 70, 70, 340]
        assert out[gap].to_list() == [None, 1, 1, 1, width - 1, width - 1, 1]


def test_missing_keys_and_unbounded_elapsed_seconds():
    frame = transactions(
        [0, 10, 20, 30, 700000],
        [10, 20, 30, 40, 50],
        [None, None, "A", "B", "A"],
        ["d", "d", None, "  ", "D"],
    ).with_columns(pl.col("DeviceInfo").cast(pl.Categorical))
    out = velocity_features(frame)
    assert out["uid_txn_count_7d"].to_list() == [None, None, 0, 0, 0]
    assert out["device_txn_count_1h"].to_list() == [0, 1, None, None, 0]
    assert out["device_amt_sum_1h"].to_list() == [0, 10, None, None, 0]
    assert out["time_since_last_txn"].to_list() == [None, None, None, None, 699980]
    assert out["device_time_since_last_txn"].to_list() == [None, 10, None, None, None]


def test_all_missing_entities_stay_separate():
    frame = transactions([5, 6], [1, 2], [None, None], [None, None])
    out = velocity_features(frame)
    assert out.shape == (2, 20)
    assert out.drop("TransactionDT", "TransactionID").null_count().row(0) == (2,) * 18


def test_all_features_match_direct_history_filter():
    rng = random.Random(42)
    n = 160
    frame = transactions(
        [rng.randrange(0, 500) * 1800 for _ in range(n)],
        [rng.randrange(0, 100000) / 100 for _ in range(n)],
        rng.choices(["A", "B", "C", None], k=n),
        rng.choices(["Linux", "iOS", None], k=n),
    ).with_columns(pl.col("TransactionAmt").cast(pl.Float32))
    rows = frame.to_dicts()
    out = velocity_features(frame)
    for row in out.iter_rows(named=True):
        txn = rows[row["TransactionID"]]
        t = txn["TransactionDT"]
        for key, prefix, gap in ENTITIES:
            prior = [r for r in rows if r[key] == txn[key] and r["TransactionDT"] < t and txn[key]]
            last = max((r["TransactionDT"] for r in prior), default=None)
            assert row[gap] == (None if last is None else t - last)
            for label, width in WINDOWS.items():
                values = [r["TransactionAmt"] for r in prior if r["TransactionDT"] >= t - width]
                assert row[f"{prefix}_txn_count_{label}"] == (len(values) if txn[key] else None)
                total = row[f"{prefix}_amt_sum_{label}"]
                if txn[key]:
                    assert total == pytest.approx(math.fsum(values), abs=1e-9)
                else:
                    assert total is None


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("TransactionID", [1, 1]),
        ("TransactionID", [1, None]),
        ("TransactionDT", [1.5, 2.0]),
        ("TransactionDT", [0, None]),
        ("TransactionDT", [-1, 1]),
        ("TransactionAmt", [0, None]),
        ("TransactionAmt", [0, -2]),
        ("TransactionAmt", [1.0, float("nan")]),
        ("TransactionAmt", [1.0, float("inf")]),
    ],
)
def test_bad_inputs_rejected(column, values):
    frame = transactions([0, 1], [10, 20], ["A", "A"], ["d", "d"])
    with pytest.raises(ValueError, match=column):
        velocity_features(frame.with_columns(pl.Series(column, values)))
