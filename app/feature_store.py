"""Atomic Redis histories for the same 58 behavioral features as the offline job."""

import hashlib
import os
import re
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter_ns

import polars as pl
from redis import Redis

from fraud_detection.behavior import AMOUNT_WINDOWS, comparison_expressions, feature_groups
from fraud_detection.features_offline import AMOUNT, ENTITIES, TIME, WINDOWS, prepare_transactions
from fraud_detection.split import KEYS
from fraud_detection.uid import SECONDS_PER_DAY, UID_FIELDS, with_uid

SCRIPT = Path(__file__).with_suffix(".lua").read_text(encoding="utf-8")
RAW_FIELDS = [*KEYS, *UID_FIELDS, AMOUNT, "DeviceInfo", "ProductCD"]
WINDOW_WIDTHS = WINDOWS | AMOUNT_WINDOWS
TTL_SECONDS = max(WINDOW_WIDTHS.values()) + SECONDS_PER_DAY
FEATURES = [name for group in feature_groups().values() for name in group]
COMPARISONS = comparison_expressions()
DERIVED = {expr.meta.output_name() for expr in COMPARISONS}
GAPS = {gap for _, _, gap in ENTITIES}
REFERENCES = {
    name: pl.Int64 if name in GAPS else pl.UInt32 if "_count_" in name else pl.Float64
    for name in FEATURES
    if name not in DERIVED
}
HISTORIES = (*ENTITIES, ("ProductCD", "product", None))


def connect() -> Redis:
    """Use the loopback port exposed by this project's Docker Compose service."""
    return Redis(
        host=os.getenv("FRAUD_REDIS_HOST", "127.0.0.1"),
        port=int(os.getenv("FRAUD_REDIS_PORT", "6379")),
        socket_connect_timeout=3,
        socket_timeout=10,
    )


def _digest(value) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _prepare(frame: pl.DataFrame) -> pl.DataFrame:
    missing = set(KEYS + [AMOUNT]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing transaction fields: {sorted(missing)}")
    for key in ("DeviceInfo", "ProductCD"):
        if key not in frame.columns:
            frame = frame.with_columns(pl.lit(None).alias(key))
    if "uid" not in frame.columns:
        if set(UID_FIELDS).issubset(frame.columns):
            frame = with_uid(frame)
        else:
            frame = frame.with_columns(pl.lit(None).alias("uid"))
    data = prepare_transactions(frame, include_product=True)
    if data[TIME].max() > (1 << 53) - 1:
        raise ValueError("Timestamp exceeds exact integer range of Redis scores")
    if not data.schema["TransactionID"].is_integer():
        raise ValueError("TransactionID must be an integer")
    return data


def _references(row, replies):
    """Translate Lua's count, decimal sum and maximum into offline reference columns."""
    result = {}
    it = iter(replies)
    for field, prefix, gap in HISTORIES:
        if row[field] is None:
            continue
        elapsed, all_n, all_sum, *windows = next(it)
        if gap:
            result[gap] = elapsed
        else:
            result["product_txn_count_all"] = all_n
            result["product_mean_amt_all"] = float(all_sum) / all_n if all_n else None
        for label, (count, total, peak) in zip(WINDOW_WIDTHS, windows, strict=True):
            if gap and label in WINDOWS:
                result[f"{prefix}_txn_count_{label}"] = count
                result[f"{prefix}_amt_sum_{label}"] = float(total)
            if label in AMOUNT_WINDOWS:
                result[f"{prefix}_mean_amt_{label}"] = float(total) / count if count else None
                if gap:
                    result[f"{prefix}_max_amt_{label}"] = float(peak) if count else None
                else:
                    result[f"product_txn_count_{label}"] = count
    return result


class FeatureStore:
    """One Lua call per event. Each non-null entity must arrive in time order."""

    def __init__(self, client: Redis | None = None, *, namespace: str = "fraud:v1"):
        if not re.fullmatch(r"[A-Za-z0-9:_-]{1,80}", namespace):
            raise ValueError("Invalid Redis namespace")
        self.client = client if client is not None else connect()
        self.namespace = namespace
        self._script = self.client.register_script(SCRIPT)

    def _request(self, row):
        keys = [f"{self.namespace}:id:{row['TransactionID']}", f"{self.namespace}:last"]
        kinds = ""
        for field, prefix, _ in HISTORIES:
            if row[field] is None:
                continue
            name = f"{self.namespace}:{prefix}:{_digest(row[field])}"
            keys.extend([name, name + ":stats", name + ":peaks"])
            kinds += prefix[0].upper()
        return keys, [row[TIME], row[AMOUNT], TTL_SECONDS, kinds, *WINDOW_WIDTHS.values()]

    def process(self, transaction: Mapping, *, timings: dict | None = None) -> dict:
        """Read pre-event features and record the event, returning only model inputs."""
        frame = pl.DataFrame([dict(transaction)])
        return self.process_batch(frame, timings=timings).drop(KEYS).row(0, named=True)

    def process_batch(self, frame: pl.DataFrame, *, timings: dict | None = None) -> pl.DataFrame:
        """Replay in (second, ID) order. Pipelining batches I/O, not atomicity."""
        data = _prepare(frame)
        output = []
        redis_ns = 0
        for chunk in data.iter_slices(256):
            rows = chunk.to_dicts()
            with self.client.pipeline(transaction=False) as pipe:
                for row in rows:
                    keys, args = self._request(row)
                    self._script(keys=keys, args=args, client=pipe)
                start = perf_counter_ns()
                replies = pipe.execute()
                redis_ns += perf_counter_ns() - start
            refs = pl.DataFrame(
                [_references(row, reply) for row, reply in zip(rows, replies, strict=True)],
                schema=REFERENCES,
            )
            output.append(chunk.hstack(refs).with_columns(COMPARISONS).select(*KEYS, *FEATURES))
        if timings is not None:
            timings["redis_ms"] = redis_ns / 1e6
        return pl.concat(output)
