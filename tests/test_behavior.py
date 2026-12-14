import math
import random

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fraud_detection.behavior import behavior_features, comparison_expressions, feature_groups
from fraud_detection.features_offline import velocity_features
from fraud_detection.split import KEYS

DAY = 86400


def events(times, amounts, uid=None, device=None, product=None):
    n = len(times)
    return pl.DataFrame(
        {
            "TransactionID": list(range(n)),
            "TransactionDT": times,
            "TransactionAmt": amounts,
            "uid": uid if uid is not None else ["U"] * n,
            "DeviceInfo": device if device is not None else ["D"] * n,
            "ProductCD": product if product is not None else ["W"] * n,
        }
    )


@pytest.mark.parametrize(("w", "width"), [("24h", DAY), ("7d", 7 * DAY), ("30d", 30 * DAY)])
def test_inclusive_lower_bound_and_current_second_excluded(w, width):
    # At width+1 only the two transactions at 1 and the one at 2 contribute.
    data = events([0, 1, 1, 2, width + 1, width + 1], [900, 20, 40, 90, 100, 200])
    out = behavior_features(data.reverse())
    for prefix in ("uid", "device", "product"):
        assert out[f"{prefix}_mean_amt_{w}"].tail(2).to_list() == [50, 50]
        assert out[f"{prefix}_amt_over_mean_{w}"].tail(2).to_list() == [2, 4]
    for prefix in ("uid", "device"):
        assert out[f"{prefix}_max_amt_{w}"][-1] == 90
        assert out[f"{prefix}_amt_over_max_{w}"][-1] == pytest.approx(200 / 90)
    assert out[f"product_txn_count_{w}"][-1] == 3
    assert out["product_txn_count_all"][-1] == 4
    assert out["product_mean_amt_all"][-1] == 262.5
    assert out["product_amt_over_mean_all"][-1] == pytest.approx(200 / 262.5)


def test_new_missing_and_returning_after_history_expires():
    data = events(
        [1, 1, 2, 3, 31 * DAY],
        [2, 4, 10, 10, 50],
        uid=["U", "U", None, "  ", "U"],
        device=["d", "e", "d", None, "f"],
        product=["W", "W", "X", None, "W"],
    )
    out = behavior_features(
        data.with_columns(pl.col("DeviceInfo", "ProductCD").cast(pl.Categorical))
    )
    assert out["is_new_uid"].to_list() == [1, 1, None, None, 0]
    assert out["is_missing_uid"].to_list() == [0, 0, 1, 1, 0]
    assert out["is_new_device"].to_list() == [1, 1, 0, None, 1]
    assert out["is_missing_device"].to_list() == [0, 0, 0, 1, 0]
    assert out["uid_mean_amt_30d"].null_count() == len(out)
    assert out["device_amt_over_max_7d"][2] == 5
    assert out["product_txn_count_all"].to_list() == [0, 0, 0, None, 2]
    assert out["product_amt_over_mean_all"][-1] == pytest.approx(50 / 3)
    assert out["product_mean_amt_30d"][-1] is None


def test_zero_denominators_and_unknown_keys():
    data = events([1, 2, 3], [0, 10, 0])
    out = behavior_features(data)
    for prefix in ("uid", "device", "product"):
        assert out[f"{prefix}_mean_amt_30d"][1] == 0
        assert out[f"{prefix}_amt_over_mean_30d"].to_list() == [None, None, 0]
    assert out["uid_amt_over_max_7d"].to_list() == [None, None, 0]
    assert out["product_amt_over_mean_all"].to_list() == [None, None, 0]
    blank = behavior_features(data.with_columns(uid=None, DeviceInfo=None, ProductCD=None))
    assert blank["is_missing_uid"].sum() == len(data)
    assert blank["product_txn_count_all"].null_count() == len(data)
    assert blank["is_new_uid"].null_count() == len(data)


def test_groups_are_disjoint_and_velocity_is_identical():
    frame = events([0, 2, 1, 2], [1, 2, 3, 4]).with_columns(isFraud=1, split=pl.lit("test"))
    out = behavior_features(frame)
    groups = feature_groups()
    assert {k: len(v) for k, v in groups.items()} == {
        "velocity": 18,
        "deviation": 24,
        "context": 16,
    }
    names = [col for group in groups.values() for col in group]
    assert len(set(names)) == len(names)
    assert out.columns == [*KEYS, *names]
    assert_frame_equal(out.select(*KEYS, *groups["velocity"]), velocity_features(frame))
    assert not set(out.columns) & {
        "uid",
        "isFraud",
        "DeviceInfo",
        "ProductCD",
        "TransactionAmt",
        "split",
    }


def test_comparisons_can_be_replayed_one_transaction_at_a_time():
    raw = events(
        [0, 1, 1, 31 * DAY],
        [25, 0, 30, 55],
        uid=["a", "a", None, "a"],
        device=[None, "x", "x", "x"],
    )
    batch = behavior_features(raw)
    expressions = comparison_expressions()
    outputs = [expr.meta.output_name() for expr in expressions]
    inputs = batch.drop(outputs).hstack(raw.select("TransactionAmt", "uid", "DeviceInfo"))
    for i in range(len(raw)):
        single = inputs.slice(i, 1).select(expressions)
        assert_frame_equal(single, batch.slice(i, 1).select(outputs))


def test_randomized_references_match_direct_history():
    rng = random.Random(42)
    n = 90
    frame = events(
        [rng.randrange(150) * DAY // 3 for _ in range(n)],
        [rng.randrange(10000) / 100 for _ in range(n)],
        *[rng.choices(["a", "b", "c", None], k=n) for _ in range(3)],
    )
    rows = frame.to_dicts()
    for actual in behavior_features(frame).iter_rows(named=True):
        row = rows[actual["TransactionID"]]
        t = row["TransactionDT"]
        for key, prefix in (("uid", "uid"), ("DeviceInfo", "device"), ("ProductCD", "product")):
            prior = [r for r in rows if r[key] == row[key] and row[key] and r["TransactionDT"] < t]
            windows = {"24h": DAY, "7d": 7 * DAY, "30d": 30 * DAY}
            if key == "ProductCD":
                windows["all"] = t
            else:
                expected = int(not prior) if row[key] else None
                assert actual[f"is_new_{prefix}"] == expected
            for w, seconds in windows.items():
                values = [r["TransactionAmt"] for r in prior if r["TransactionDT"] >= t - seconds]
                refs = {"mean": math.fsum(values) / len(values) if values else None}
                if key == "ProductCD":
                    assert actual[f"product_txn_count_{w}"] == (len(values) if row[key] else None)
                else:
                    refs["max"] = max(values, default=None)
                for stat, ref in refs.items():
                    ratio = row["TransactionAmt"] / ref if ref else None
                    assert actual[f"{prefix}_{stat}_amt_{w}"] == pytest.approx(ref)
                    assert actual[f"{prefix}_amt_over_{stat}_{w}"] == pytest.approx(ratio)
