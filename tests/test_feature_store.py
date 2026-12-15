"""Integration checks against a dedicated, short-lived namespace on real Redis."""

import os
from concurrent.futures import ThreadPoolExecutor

import polars as pl
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.day14 import compare, temporary_store
from app.feature_store import FEATURES, TTL_SECONDS, FeatureStore, connect
from fraud_detection.behavior import behavior_features
from fraud_detection.uid import SECONDS_PER_DAY as DAY
from fraud_detection.uid import with_uid


@pytest.fixture
def store():
    with connect() as client:
        try:
            client.ping()
        except (RedisConnectionError, RedisTimeoutError):
            if os.getenv("FRAUD_REDIS_REQUIRED") == "1":
                raise
            pytest.skip("Start Redis with docker compose up -d --wait redis")
        with temporary_store(client) as isolated:
            yield isolated


def event(identifier, second, amount=1.0, uid="u", device="d", product="W"):
    return {
        "TransactionID": identifier,
        "TransactionDT": second,
        "TransactionAmt": float(amount),
        "uid": uid,
        "DeviceInfo": device,
        "ProductCD": product,
    }


def test_all_window_boundaries_and_ties(store):
    seconds = [0, 0, 1, 2, 2]
    for width in (3600, 21600, DAY, 7 * DAY, 30 * DAY):
        seconds.extend([width - 1, width, width, width + 1, width + 2, width + 3])
    frame = pl.DataFrame([event(i, t, (len(seconds) - i) / 7) for i, t in enumerate(seconds)])
    online = store.process_batch(frame.reverse())
    assert len(FEATURES) == 58
    compare(online, behavior_features(frame))
    assert online["uid_txn_count_1h"][:3].to_list() == [0, 0, 2]
    assert online["uid_txn_count_1h"][6:9].to_list() == [6, 6, 6]


def test_null_keys_and_zero_references_are_not_cold_starts(store):
    result = store.process({"TransactionID": 0, "TransactionDT": 0, "TransactionAmt": 10})
    assert result["is_missing_uid"] == result["is_missing_device"] == 1
    assert result["uid_txn_count_1h"] is result["is_new_uid"] is None
    frame = pl.DataFrame(
        [
            event(1, 0, 0),
            event(2, 1, 0, None, " ", None),
            event(3, 2, 3, " ", None, ""),
            event(4, 3, 4),
            event(5, 4, 2, "other", "other", "C"),
            event(6, 5, 3, None, "d", "W"),
        ]
    )
    online = store.process_batch(frame)
    compare(online, behavior_features(frame))
    assert online["is_new_uid"].to_list() == [1, None, None, 0, 1, None]
    assert online["uid_amt_over_mean_24h"][3] is None
    assert online["product_amt_over_mean_all"][3] is None


def test_raw_uid_and_missing_parts_across_pipeline_batches(store):
    frame = (
        pl.DataFrame(
            [
                event(i, DAY + i // 3, i % 19 / 10, device=f"d{i % 4}", product=f"p{i % 5}")
                for i in range(521)
            ]
        )
        .drop("uid")
        .with_columns(
            pl.lit(42).alias("card1"),
            (pl.col("TransactionID") % 7).alias("addr1"),
            pl.when(pl.col("TransactionID") % 13 != 0).then(1).alias("D1"),
            pl.col("TransactionAmt").cast(pl.Float32),
            pl.lit(1).alias("isFraud"),
        )
    )
    online = store.process_batch(frame)
    compare(online, behavior_features(with_uid(frame)))
    assert "isFraud" not in online.columns
    assert online["uid_txn_count_1h"][0] is None


def test_sorted_sets_trim_history_and_keep_long_term_references(store):
    client = store.client
    store.process(event(1, 0, 9))
    store.process(event(2, 0, 3))
    keys = list(client.scan_iter(match=f"{store.namespace}:uid:*"))
    z = next(k for k in keys if client.type(k) == b"zset")
    assert [score for _, score in client.zrange(z, 0, -1, withscores=True)] == [0, 0]
    assert 30 * DAY < client.ttl(z) <= TTL_SECONDS
    store.process(event(3, 30 * DAY, 6))
    assert client.zcard(z) == 3
    store.process(event(4, 30 * DAY + 1, 2))
    assert client.zcard(z) == 2
    # Simulate idle expiry without waiting 31 days or altering the server clock.
    for key in client.scan_iter(match=f"{store.namespace}:*"):
        if client.ttl(key) > 0:
            client.expire(key, 0)
    result = store.process(event(5, 61 * DAY + 1, 10))
    assert result["time_since_last_txn"] == result["device_time_since_last_txn"] == 31 * DAY
    assert result["is_new_uid"] == result["is_new_device"] == 0
    assert result["uid_max_amt_30d"] is None
    assert result["product_txn_count_30d"] == 0
    assert result["product_txn_count_all"] == 4
    assert result["product_mean_amt_all"] == 5


def test_incomplete_active_history_is_rejected(store):
    store.process(event(1, 10))
    for key in store.client.scan_iter(match=f"{store.namespace}:product:*"):
        if store.client.type(key) == b"zset":
            store.client.expire(key, 0)
    with pytest.raises(ResponseError, match="HISTORY_EXPIRED"):
        store.process(event(2, 11))
    result = store.process(event(2, 12, product="C"))
    assert result["uid_txn_count_1h"] == result["device_txn_count_1h"] == 1


def test_duplicate_and_late_product_fail_before_any_write(store):
    store.process(event(1, 1, 5))
    store.process(event(2, 3, 7, "other", "other"))
    with pytest.raises(ResponseError, match="DUPLICATE_TRANSACTION"):
        store.process(event(1, 4, 100))
    with pytest.raises(ResponseError, match="OUT_OF_ORDER"):
        store.process(event(3, 2, 100))
    result = store.process(event(3, 4, 2))
    assert result["uid_amt_sum_1h"] == result["device_amt_sum_1h"] == 5
    assert result["product_txn_count_all"] == 2


def test_concurrent_ties_and_duplicate_claim(store):
    store.process(event(0, 0, 7))
    with ThreadPoolExecutor(max_workers=6) as workers:
        results = list(workers.map(store.process, [event(i, 1, i) for i in range(1, 13)]))
        assert all(row["uid_amt_sum_1h"] == 7 for row in results)
        attempts = [workers.submit(store.process, event(13, 2)) for _ in range(6)]
        errors = [job.exception() for job in attempts if job.exception() is not None]
    assert len(errors) == 5
    assert all(isinstance(e, ResponseError) and "DUPLICATE_TRANSACTION" in str(e) for e in errors)
    result = store.process(event(14, 3))
    assert result["product_txn_count_all"] == result["uid_txn_count_1h"] == 14
    assert result["device_amt_sum_1h"] == 7 + sum(range(1, 13)) + 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("TransactionDT", -1),
        ("TransactionDT", 2**53),
        ("TransactionID", 0.5),
        ("TransactionAmt", -0.01),
        ("TransactionAmt", float("nan")),
    ],
)
def test_invalid_inputs_do_not_change_history(store, field, value):
    with pytest.raises(ValueError):
        store.process({**event(1, 1), field: value})
    assert store.process(event(1, 2))["is_new_uid"] == 1


def test_reject_unsafe_namespace():
    with pytest.raises(ValueError, match="namespace"):
        FeatureStore(namespace="*")
