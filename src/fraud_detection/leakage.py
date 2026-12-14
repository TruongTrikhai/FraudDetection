"""Check the row-local UID and all history features against changes after a time cut."""

import polars as pl
from polars.testing import assert_frame_equal

from fraud_detection.behavior import behavior_features
from fraud_detection.split import KEYS
from fraud_detection.uid import UID_FIELDS, with_uid

HISTORY_INPUTS = [*KEYS, *UID_FIELDS, "DeviceInfo", "ProductCD", "TransactionAmt"]


def _compute(raw: pl.DataFrame) -> pl.DataFrame:
    return behavior_features(with_uid(raw))


def audited_history(raw: pl.DataFrame, cutoff: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """Rebuild the past alone, with the real future, and with a perturbed, shuffled future."""
    past = raw.filter(pl.col("TransactionDT") <= cutoff)
    future = raw.filter(pl.col("TransactionDT") > cutoff)
    if past.is_empty() or future.is_empty():
        raise ValueError("Time cut must leave non-empty past and future")
    expected = _compute(past)
    full = _compute(raw)
    assert_frame_equal(expected, full.head(past.height), check_exact=True)

    # Keep all timestamps and IDs, but change the values carried at future times.
    mutated = future.with_columns(
        pl.col(*UID_FIELDS, "DeviceInfo", "ProductCD").reverse(),
        (pl.col("TransactionAmt").reverse() + 1).alias("TransactionAmt"),
    )
    shuffled = pl.concat([past, mutated]).sample(fraction=1.0, shuffle=True, seed=seed)
    replay = _compute(shuffled)
    assert_frame_equal(expected, replay.head(past.height), check_exact=True)
    return full, {
        "cutoff": cutoff,
        "past_rows": past.height,
        "future_rows": future.height,
        "feature_count": expected.width - len(KEYS),
        "prefix_equal": True,
        "perturbed_future_equal": True,
    }
