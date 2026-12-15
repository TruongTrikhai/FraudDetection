"""Reject partial runs and calculate percentiles from unrounded Locust samples."""

import numpy as np
import polars as pl
import pytest

from app.day18 import percentiles, summarize
from app.decision_log import STAGES


def sample_frames():
    expected = pl.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [8, 9, 10],
            "M4": ["APPROVE", "STEP_UP", "BLOCK"],
            "tuned": [0.01, 0.1, 0.9],
            "platt": [0.02, 0.12, 0.93],
        }
    )
    replies = pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 11, 12, 13],
            "action": ["APPROVE", "STEP_UP", "BLOCK"] * 2,
            "raw_probability": [0.01, 0.1, 0.9] * 2,
            "fraud_probability": [0.02, 0.12, 0.93] * 2,
            "reason_count": [1] * 6,
            "http_ms": [999, 10, 20, 999, 30, 40],
        }
    )
    logs = replies.drop("reason_count", "http_ms").with_columns(
        pl.Series("TransactionDT", [8, 9, 10] * 2),
        pl.Series("reasons", [["test"]] * 6),
        *(pl.Series(name, [999, 1, 2, 999, 3, 4]) for name in STAGES),
    )
    return replies, logs, expected


def test_percentiles_align_by_id_and_exclude_warmup_per_user():
    replies, logs, expected = sample_frames()
    result = summarize(replies.reverse(), logs, expected, 2, 10, 1, 2.0)
    assert result["measured_requests"] == 4
    assert result["requests_per_second"] == 2.0
    assert result["matched_decisions"] == 6
    assert result["latency_ms"]["http_ms"] == pytest.approx({"p50": 25, "p95": 38.5, "p99": 39.7})
    for stage in STAGES:
        assert result["latency_ms"][stage] == pytest.approx({"p50": 2.5, "p95": 3.85, "p99": 3.97})


def test_invalid_run_must_not_publish_benchmark():
    replies, logs, expected = sample_frames()
    for wrong in (
        logs.slice(1),
        pl.concat([logs.head(5), logs.head(1)]),
        logs.with_columns(action=pl.lit("APPROVE")),
        logs.with_columns(fraud_probability=pl.lit(float("nan"))),
        logs.with_columns(redis_ms=pl.lit(1000.0)),
        logs.with_columns(reasons=pl.lit([])),
    ):
        with pytest.raises(ValueError):
            summarize(replies, wrong, expected, 2, 10, 1, 1)
    with pytest.raises(ValueError):
        summarize(replies.head(5), logs, expected, 2, 10, 1, 1)


@pytest.mark.parametrize("values", [[], [-1], [np.inf], [1, np.nan]])
def test_percentiles_reject_invalid_samples(values):
    with pytest.raises(ValueError):
        percentiles(np.asarray(values))
