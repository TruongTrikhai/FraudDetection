"""Day 15. Exercise the same parity check on real Redis in CI without IEEE-CIS files."""

from random import Random

import polars as pl
import pytest

from app.day14 import TOLERANCE, compare, temporary_store
from app.day15 import RAW_FIELDS, replay, train_events
from fraud_detection.behavior import behavior_features
from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.uid import SECONDS_PER_DAY as DAY
from fraud_detection.uid import with_uid


def raw_history():
    """More than 30 days of mixed keys, repeated seconds and incomplete identities."""
    rng = Random(791)
    rows = []
    second = 0
    for i in range(2500):
        second += rng.choice([0, 1, 60, 3600, 7200])
        rows.append(
            {
                "TransactionDT": second,
                "TransactionID": i,
                "TransactionAmt": rng.randrange(100_000) / 100,
                "card1": rng.randrange(70),
                "addr1": rng.choice([1, 2, 3, None]),
                "D1": second // DAY,
                "DeviceInfo": rng.choice(["A", "B", " ", None]),
                "ProductCD": rng.choice(["W", "H", "C", None]),
            }
        )
    return pl.DataFrame(rows).with_columns(pl.col("TransactionAmt").cast(pl.Float32))


def test_parity_on_1000_random_transactions(store):
    events = raw_history()
    result = replay(events.reverse(), store, seed=load_config()["seed"])
    assert result["history_rows"] == 2500
    assert result["sample_rows"] == 1000
    assert result["sample_cells"] == 58_000
    assert result["sample_max_abs_error"] < 1e-6
    assert result["history_max_abs_error"] < 1e-6
    assert result["sample_tied_seconds_rows"] > 0
    counts = [result[f"sample_{kind}_uid"] for kind in ("new", "missing", "returning")]
    assert min(counts) > 0 and sum(counts) == 1000


def test_replay_cleanup_after_failure_keeps_other_histories(store):
    rows = raw_history().head(2).with_columns(ProductCD=pl.lit("W")).to_dicts()
    rows[1]["TransactionDT"] = rows[0]["TransactionDT"] + 1
    store.process(rows[0])
    with pytest.raises(RuntimeError, match="interrupted"), temporary_store(store.client) as other:
        other.process(rows[0])
        raise RuntimeError("interrupted")
    assert not list(store.client.scan_iter(match=f"{other.namespace}:*"))
    assert store.process(rows[1])["product_txn_count_all"] == 1


@pytest.mark.parametrize(
    ("label", "width"),
    [("1h", 3600), ("6h", 21600), ("24h", DAY), ("7d", 7 * DAY), ("30d", 30 * DAY)],
)
def test_single_event_api_uses_strictly_prior_seconds(store, label, width):
    # The two transactions at t=1 enter together and leave together.
    times = [0, 1, 1, width + 1, width + 1, width + 2]
    amounts = [900, 20, 40, 100, 200, 10]
    rows = [
        {
            "TransactionDT": t,
            "TransactionID": i,
            "TransactionAmt": amounts[i],
            "card1": 3,
            "addr1": 4,
            "D1": t // DAY,
            "DeviceInfo": "A",
            "ProductCD": "W",
        }
        for i, t in enumerate(times)
    ]
    expected = behavior_features(with_uid(pl.DataFrame(rows)))
    actual = [store.process(row) for row in rows]
    assert actual == expected.drop("TransactionDT", "TransactionID").to_dicts()
    for prefix in ("uid", "device"):
        if width <= 7 * DAY:
            assert [r[f"{prefix}_txn_count_{label}"] for r in actual[-3:]] == [2, 2, 2]
            assert [r[f"{prefix}_amt_sum_{label}"] for r in actual[-3:]] == [60, 60, 300]
        if width >= DAY:
            assert [r[f"{prefix}_max_amt_{label}"] for r in actual[-3:]] == [40, 40, 200]
    if width >= DAY:
        assert [r[f"product_mean_amt_{label}"] for r in actual[-3:]] == [30, 30, 150]


def test_train_loader_checks_split_and_excludes_labels(tmp_path):
    rows = raw_history().with_columns(isFraud=1)
    merged = tmp_path / "merged.parquet"
    rows.write_parquet(merged)
    config = {**load_config(), "merged_sha256": sha256(merged)}
    train = train_events(tmp_path, config)
    assert train.columns == RAW_FIELDS and "isFraud" not in train.columns
    index = pl.read_parquet(tmp_path / "split_index.parquet")
    assert train.height == index.filter(pl.col("split") == "train").height < rows.height
    index.with_columns(split=pl.lit("train")).write_parquet(tmp_path / "split_index.parquet")
    with pytest.raises(ValueError, match="split_index"):
        train_events(tmp_path, config)


def test_no_rounding_or_relative_tolerance():
    ref = behavior_features(with_uid(raw_history().head(4)))
    column = "uid_amt_sum_1h"
    zeros = ref.with_columns(pl.lit(0.0).alias(column))
    below = zeros.with_columns(pl.lit(TOLERANCE / 2).alias(column))
    assert compare(below, zeros) == TOLERANCE / 2
    at_limit = zeros.with_columns(pl.lit(TOLERANCE).alias(column))
    with pytest.raises((ValueError, AssertionError)):
        compare(at_limit, zeros)
    large = ref.with_columns(pl.lit(1e9).alias(column))
    with pytest.raises(AssertionError):
        compare(large.with_columns(pl.col(column) + 2e-6), large)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_matching_nonfinite_values_cannot_pass(invalid):
    ref = behavior_features(with_uid(raw_history().head(4)))
    bad = ref.with_columns(pl.lit(invalid).alias("uid_amt_sum_1h"))
    with pytest.raises(ValueError, match="Non-finite"):
        compare(bad, bad)


def test_keys_null_positions_and_integer_counts_must_match():
    ref = behavior_features(with_uid(raw_history().head(4)))
    for wrong in (
        ref.reverse(),
        ref.with_columns(pl.col("uid_txn_count_1h").cast(pl.Int64)),
        ref.with_columns(pl.col("product_txn_count_all").fill_null(0) + 1),
        ref.with_columns(pl.col("time_since_last_txn").fill_null(0)),
    ):
        with pytest.raises(AssertionError):
            compare(wrong, ref)
