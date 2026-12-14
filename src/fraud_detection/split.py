"""Chronological split of IEEE-CIS training rows. No label is used to choose cuts."""

from datetime import datetime

import polars as pl

SLICES = ("train", "calibration", "test")
KEYS = ["TransactionDT", "TransactionID"]


def validate_split(index: pl.DataFrame, expected_rows: int) -> None:
    """Reject missing, duplicated, interleaved or time-overlapping assignments."""
    ids = index["TransactionID"]
    times = index["TransactionDT"]
    if index.height != expected_rows or ids.null_count() or ids.n_unique() != expected_rows:
        raise ValueError("Expected exactly one assignment per non-null TransactionID")
    if times.null_count() or not times.is_sorted():
        raise ValueError("TransactionDT must be non-null and sorted")
    if index["split"].rle().struct.field("value").to_list() != list(SLICES):
        raise ValueError("Expected non-empty, contiguous train, calibration and test slices")
    edges = index.group_by("split", maintain_order=True).agg(
        pl.col("TransactionDT").first().alias("start"),
        pl.col("TransactionDT").last().alias("end"),
    )
    if not (edges[0, "end"] < edges[1, "start"] and edges[1, "end"] < edges[2, "start"]):
        raise ValueError("Overlapping TransactionDT ranges across slices")


def temporal_split(frame: pl.DataFrame, config: dict) -> pl.DataFrame:
    """Return a compact index sorted by time, then ID, with a simulated date for display."""
    if not frame.schema["TransactionDT"].is_integer() or frame["TransactionDT"].null_count():
        raise ValueError("TransactionDT must contain non-null integer seconds")
    ordered = frame.select(KEYS).sort(KEYS)
    times = ordered["TransactionDT"]
    # The position of the first row of each new timestamp is a legal cut.
    cuts = pl.arg_where(times != times.shift(1), eager=True).cast(pl.Int64)
    if len(cuts) < 2:
        raise ValueError("Need at least three distinct timestamps for chronological splitting")

    n = ordered.height
    ratios = config["split"]
    # arg_min picks the earlier boundary in a tie. Reserve one cut for the second step.
    first = (cuts[:-1] - round(n * ratios["train"], 9)).abs().arg_min()
    train_end = cuts[first]
    remaining = cuts[first + 1 :]
    target = round(n * (ratios["train"] + ratios["calibration"]), 9)
    calibration_end = remaining[(remaining - target).abs().arg_min()]

    origin = datetime.fromisoformat(config["simulated_origin"])
    index = ordered.with_columns(
        (pl.lit(origin) + pl.duration(seconds=pl.col("TransactionDT"))).alias("simulated_at"),
        pl.when(pl.col("TransactionDT") < times[train_end])
        .then(pl.lit("train"))
        .when(pl.col("TransactionDT") < times[calibration_end])
        .then(pl.lit("calibration"))
        .otherwise(pl.lit("test"))
        .alias("split"),
    )
    validate_split(index, n)
    return index
