"""Row-local proxy identifiers for IEEE-CIS transaction history."""

import polars as pl

UID_FIELDS = ("card1", "addr1", "D1")
SECONDS_PER_DAY = 86_400


def with_uid(frame: pl.DataFrame) -> pl.DataFrame:
    """Append card1|addr1|day-D1. Incomplete keys stay null and must not share history."""
    if not frame.schema["TransactionDT"].is_integer() or frame["TransactionDT"].null_count():
        raise ValueError("TransactionDT must contain non-null integer seconds")

    parts = {}
    for name in UID_FIELDS:
        series = frame[name]
        if series.dtype.is_float():
            series = series.fill_nan(None)
            if not series.drop_nulls().is_finite().all() or (series != series.floor()).any():
                raise ValueError(f"{name} must contain whole numbers or nulls")
        elif not series.dtype.is_integer() and series.dtype != pl.Null:
            raise ValueError(f"{name} must be numeric")
        parts[name] = series.cast(pl.Int64)

    day = frame["TransactionDT"].cast(pl.Int64) // SECONDS_PER_DAY
    uid = pl.concat_str(
        [parts["card1"], parts["addr1"], day - parts["D1"]],
        separator="|",
        ignore_nulls=False,
    )
    return frame.with_columns(uid.alias("uid"))
