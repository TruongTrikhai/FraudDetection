"""Transaction velocities from strictly earlier seconds, without labels or split resets."""

import polars as pl

from fraud_detection.split import KEYS

TIME = "TransactionDT"
AMOUNT = "TransactionAmt"
WINDOWS = {"1h": 3600, "6h": 21600, "24h": 86400, "7d": 604800}
# Grouping field, column prefix and elapsed-seconds feature.
ENTITIES = (
    ("uid", "uid", "time_since_last_txn"),
    ("DeviceInfo", "device", "device_time_since_last_txn"),
)


def _history(frame: pl.DataFrame, key: str, prefix: str, gap: str) -> pl.DataFrame:
    """One result per key and second. Null keys never enter a history."""
    # Collapse ties first. A later second still sees every transaction in the group.
    seconds = (
        frame.select(key, TIME, AMOUNT)
        .filter(pl.col(key).is_not_null())
        .group_by(key, TIME)
        .agg(pl.len().alias("n"), pl.col(AMOUNT).sum().alias("amount"))
        .sort(key, TIME)
    )
    result = seconds.select(key, TIME, pl.col(TIME).diff().over(key).alias(gap))
    for label, width in WINDOWS.items():
        totals = seconds.rolling(
            index_column=TIME, group_by=key, period=f"{width}i", closed="left"
        ).agg(
            pl.col("n").sum().fill_null(0).alias(f"{prefix}_txn_count_{label}"),
            pl.col("amount").sum().fill_null(0.0).alias(f"{prefix}_amt_sum_{label}"),
        )
        # A parallel rolling aggregation can return keys in a different order.
        result = result.join(totals, on=[key, TIME], how="inner", validate="1:1")
        if result.height != seconds.height:
            raise ValueError("Rolling results do not align with the key and timestamp")
    return result


def prepare_transactions(frame: pl.DataFrame, *, include_product: bool = False) -> pl.DataFrame:
    """Validate only the fields used by the history calculations and normalize blank keys."""
    entities = ["uid", "DeviceInfo"]
    if include_product:
        entities.append("ProductCD")
    required = [*KEYS, AMOUNT, *entities]
    if missing := set(required) - set(frame.columns):
        raise ValueError(f"Missing velocity inputs: {sorted(missing)}")
    if frame.is_empty():
        raise ValueError("Expected at least one transaction")
    ids = frame["TransactionID"]
    if ids.null_count() or ids.n_unique() != frame.height:
        raise ValueError("TransactionID must be unique and non-null")
    time = frame[TIME]
    if not time.dtype.is_integer() or time.null_count() or time.min() < 0:
        raise ValueError("TransactionDT must contain non-negative integer seconds")
    amount = frame[AMOUNT]
    if (
        not amount.dtype.is_numeric()
        or amount.null_count()
        or not amount.is_finite().all()
        or amount.min() < 0
    ):
        raise ValueError("TransactionAmt must be finite and non-negative")

    data = (
        frame.select(required)
        .with_columns(
            pl.col(TIME).cast(pl.Int64),
            pl.col(AMOUNT).cast(pl.Float64),
            pl.col(entities).cast(pl.String),
        )
        .sort(KEYS)
    )
    return data.with_columns(
        pl.when(pl.col(key).str.strip_chars() != "").then(pl.col(key)).alias(key)
        for key in entities
    )


def velocity_features(frame: pl.DataFrame) -> pl.DataFrame:
    """Return one row per transaction, sorted by time and ID. Window bounds are [t-W, t)."""
    data = prepare_transactions(frame)
    for key, prefix, gap in ENTITIES:
        history = _history(data, key, prefix, gap)
        data = data.join(
            history, on=[key, TIME], how="left", validate="m:1", maintain_order="left"
        ).drop(key)
    return data.drop(AMOUNT)
