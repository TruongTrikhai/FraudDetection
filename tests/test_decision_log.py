"""Background writer safety, lifecycle and backpressure."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import polars as pl
import pytest

from app.decision_log import SCHEMA, DecisionLog, LogUnavailable


def enqueue(log, identifier):
    with log.reserve() as row:
        row.update(TransactionID=identifier, action="APPROVE", reasons=[])


def test_shutdown_drains_all_batches_and_restart_keeps_files(tmp_path):
    with (
        DecisionLog(tmp_path, batch_size=10, flush_seconds=60) as log,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        list(pool.map(lambda i: enqueue(log, i), range(37)))
    assert len(list(tmp_path.glob("*.parquet"))) == 4
    with DecisionLog(tmp_path) as fresh:
        enqueue(fresh, 37)
    rows = pl.read_parquet(tmp_path / "*.parquet")
    assert rows.schema == SCHEMA
    assert sorted(rows["TransactionID"].to_list()) == list(range(38))
    assert not list(tmp_path.glob("*.tmp"))


def test_idle_timeout_publishes_before_shutdown(tmp_path, monkeypatch):
    published = Event()
    log = DecisionLog(tmp_path, batch_size=10, flush_seconds=0.05)
    publish = log._publish

    def signal(rows):
        publish(rows)
        published.set()

    monkeypatch.setattr(log, "_publish", signal)
    with log:
        enqueue(log, 42)
        assert published.wait(5)
        assert pl.read_parquet(tmp_path / "*.parquet")["TransactionID"].to_list() == [42]


def test_slow_disk_cannot_block_request_or_grow_queue(tmp_path, monkeypatch):
    writing, resume = Event(), Event()
    log = DecisionLog(tmp_path, batch_size=1, capacity=1)
    publish = log._publish

    def slow(rows):
        writing.set()
        assert resume.wait(5)
        publish(rows)

    monkeypatch.setattr(log, "_publish", slow)
    with log:
        with pytest.raises(ValueError, match="rejected"), log.reserve():
            raise ValueError("rejected")
        enqueue(log, 1)
        try:
            assert writing.wait(5)
            with pytest.raises(LogUnavailable, match="FULL"):
                enqueue(log, 2)
        finally:
            resume.set()
    assert pl.read_parquet(tmp_path / "*.parquet")["TransactionID"].to_list() == [1]


def test_write_failure_is_visible_and_never_publishes_partial_files(tmp_path, monkeypatch):
    def disk_full(frame, target, **kwargs):
        target.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", disk_full)
    with (
        pytest.raises(LogUnavailable, match="could not flush"),
        DecisionLog(tmp_path, batch_size=1) as log,
    ):
        enqueue(log, 1)
        log._writer.join(timeout=5)
        with pytest.raises(LogUnavailable, match="UNAVAILABLE"):
            enqueue(log, 2)
    assert not list(tmp_path.iterdir())
