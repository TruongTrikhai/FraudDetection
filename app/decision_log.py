"""Bounded background Parquet writer for accepted decisions, one per API worker."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import BoundedSemaphore, Thread
from time import monotonic
from uuid import uuid4

import polars as pl

from app.schemas import Costs, Decision

STAGES = ("feature_store_ms", "redis_ms", "model_wait_ms", "scoring_ms", "reasons_ms")
SCHEMA = {
    "recorded_at": pl.Datetime("us", time_zone="UTC"),
    "TransactionID": pl.Int64,
    "TransactionDT": pl.Int64,
    "TransactionAmt": pl.Float64,
    "policy": pl.String,
    "action": pl.String,
    "raw_probability": pl.Float64,
    "fraud_probability": pl.Float64,
    "expected_costs_usd": pl.Struct({key: pl.Float64 for key in Costs.model_fields}),
    "history": pl.Struct(
        {
            "is_missing_uid": pl.Boolean,
            "is_new_uid": pl.Boolean,
            "uid_txn_count_1h": pl.UInt32,
        }
    ),
    "raw_score": pl.Float64,
    "base_value": pl.Float64,
    "other_contribution": pl.Float64,
    "reasons": pl.List(
        pl.Struct(
            {
                "feature": pl.String,
                "code": pl.String,
                "label": pl.String,
                "contribution": pl.Float64,
            }
        )
    ),
    **dict.fromkeys(STAGES, pl.Float64),
}


def log_record(raw: dict, decision: Decision, timings: dict) -> dict:
    """Only retain the transaction key, time, amount, decision and timing fields."""
    row = decision.model_dump()
    explanation = row.pop("explanation")
    return {
        "recorded_at": datetime.now(UTC),
        "TransactionDT": raw["TransactionDT"],
        "TransactionAmt": raw["TransactionAmt"],
        **row,
        **explanation,
        **{stage: timings[stage] for stage in STAGES},
    }


class LogUnavailable(RuntimeError):
    pass


class DecisionLog:
    """Reserve capacity before Redis. Return it only after publication or rejected input."""

    def __init__(self, directory: Path, *, batch_size=128, flush_seconds=1.0, capacity=4096):
        if min(batch_size, flush_seconds, capacity) <= 0:
            raise ValueError("Log limits must be positive")
        self.directory = directory
        self.batch_size = min(batch_size, capacity)
        self.flush_seconds = flush_seconds
        self._slots = BoundedSemaphore(capacity)
        self._queue: SimpleQueue[dict | None] = SimpleQueue()
        self._writer = Thread(target=self._run, name="decision-log", daemon=True)
        self._failure: Exception | None = None
        self._closed = False

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self._writer.start()
        return self

    def __exit__(self, *args):
        # FastAPI drains requests before lifespan teardown. The sentinel follows all rows.
        self._closed = True
        self._queue.put(None)
        self._writer.join()
        if self._failure is not None:
            raise LogUnavailable("Decision log could not flush") from self._failure

    def check(self):
        if self._failure is not None or self._closed or not self._writer.is_alive():
            raise LogUnavailable("DECISION_LOG_UNAVAILABLE") from self._failure

    @contextmanager
    def reserve(self) -> Iterator[dict]:
        self.check()
        if not self._slots.acquire(blocking=False):
            raise LogUnavailable("DECISION_LOG_FULL")
        try:
            row = {}
            yield row
            self.check()
            self._queue.put(row)
        except BaseException:
            self._slots.release()
            raise

    def _publish(self, rows):
        target = self.directory / f"decisions-{uuid4().hex}.parquet"
        pending = target.with_suffix(".tmp")
        try:
            pl.DataFrame(rows, schema=SCHEMA).write_parquet(pending, compression="zstd")
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
        self._slots.release(len(rows))

    def _run(self):
        try:
            while (first := self._queue.get()) is not None:
                rows = [first]
                deadline = monotonic() + self.flush_seconds
                while len(rows) < self.batch_size:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        break
                    try:
                        item = self._queue.get(timeout=remaining)
                    except Empty:
                        break
                    if item is None:
                        self._publish(rows)
                        return
                    rows.append(item)
                self._publish(rows)
        except Exception as exc:
            self._failure = exc
            logging.exception("Decision log writer stopped")
