"""Amount deviations and context calculated from strictly earlier transactions."""

import polars as pl

from fraud_detection.features_offline import (
    AMOUNT,
    ENTITIES,
    TIME,
    WINDOWS,
    prepare_transactions,
    velocity_features,
)
from fraud_detection.split import KEYS
from fraud_detection.uid import SECONDS_PER_DAY

AMOUNT_WINDOWS = {"24h": WINDOWS["24h"], "7d": WINDOWS["7d"], "30d": 30 * SECONDS_PER_DAY}
PRODUCT_WINDOWS = (*AMOUNT_WINDOWS, "all")


def _divide(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
    """A missing or non-positive reference has no meaningful ratio."""
    return numerator.cast(pl.Float64) / pl.when(denominator > 0).then(denominator)


def _amount_history(data: pl.DataFrame, key: str, prefix: str) -> pl.DataFrame:
    """Aggregate per second before rolling. Means are weighted by transaction count."""
    product = key == "ProductCD"
    seconds = (
        data.select(key, TIME, AMOUNT)
        .filter(pl.col(key).is_not_null())
        .group_by(key, TIME)
        .agg(
            pl.len().alias("n"),
            pl.col(AMOUNT).sum().alias("total"),
            pl.col(AMOUNT).max().alias("peak"),
        )
        .sort(key, TIME)
    )
    result = seconds.select(key, TIME)
    if product:
        # Exclude the entire current second from the expanding group statistics.
        prior = seconds.select(pl.col("n", "total").cum_sum().shift(1).fill_null(0).over(key))
        result = result.hstack(
            prior.select(
                pl.col("n").alias("product_txn_count_all"),
                _divide(pl.col("total"), pl.col("n")).alias("product_mean_amt_all"),
            )
        )
    for label, width in AMOUNT_WINDOWS.items():
        rolling = seconds.rolling(TIME, group_by=key, period=f"{width}i", closed="left")
        extra = (
            pl.col("n").sum().fill_null(0).alias(f"product_txn_count_{label}")
            if product
            else pl.col("peak").max().alias(f"{prefix}_max_amt_{label}")
        )
        stats = rolling.agg(
            _divide(pl.col("total").sum(), pl.col("n").sum()).alias(f"{prefix}_mean_amt_{label}"),
            extra,
        )
        result = result.join(stats, on=[key, TIME], how="inner", validate="1:1")
        if result.height != seconds.height:
            raise ValueError("Amount references do not align with the key and timestamp")
    return result


def comparison_expressions() -> list[pl.Expr]:
    """Shared row rules given a current amount, key availability and historical aggregates."""
    expressions = []
    for key, prefix, gap in ENTITIES:
        expressions.extend(
            [
                pl.col(key).is_null().cast(pl.UInt8).alias(f"is_missing_{prefix}"),
                pl.when(pl.col(key).is_not_null())
                .then(pl.col(gap).is_null())
                .cast(pl.UInt8)
                .alias(f"is_new_{prefix}"),
            ]
        )
        for label in AMOUNT_WINDOWS:
            for stat in ("mean", "max"):
                reference = pl.col(f"{prefix}_{stat}_amt_{label}")
                expressions.append(
                    _divide(pl.col(AMOUNT), reference).alias(f"{prefix}_amt_over_{stat}_{label}")
                )
    for label in PRODUCT_WINDOWS:
        expressions.append(
            _divide(pl.col(AMOUNT), pl.col(f"product_mean_amt_{label}")).alias(
                f"product_amt_over_mean_{label}"
            )
        )
    return expressions


def feature_groups() -> dict[str, list[str]]:
    """Ordered, disjoint model inputs for the three planned ablations."""
    velocity, deviation, context = [], [], []
    for _, prefix, gap in ENTITIES:
        velocity.append(gap)
        for w in WINDOWS:
            velocity.extend([f"{prefix}_txn_count_{w}", f"{prefix}_amt_sum_{w}"])
        for w in AMOUNT_WINDOWS:
            for stat in ("mean", "max"):
                deviation.extend([f"{prefix}_{stat}_amt_{w}", f"{prefix}_amt_over_{stat}_{w}"])
        context.extend([f"is_missing_{prefix}", f"is_new_{prefix}"])
    for w in PRODUCT_WINDOWS:
        context.extend(
            [f"product_txn_count_{w}", f"product_mean_amt_{w}", f"product_amt_over_mean_{w}"]
        )
    return {"velocity": velocity, "deviation": deviation, "context": context}


def behavior_features(frame: pl.DataFrame) -> pl.DataFrame:
    """Build the full feature table. Never propagate labels, IDs of entities or raw amounts."""
    data = prepare_transactions(frame, include_product=True)
    velocity = velocity_features(data)
    if not data.select(KEYS).equals(velocity.select(KEYS)):
        raise ValueError("Velocity rows do not match transactions")
    enriched = data.hstack(velocity.drop(KEYS))
    for key, prefix in [("uid", "uid"), ("DeviceInfo", "device"), ("ProductCD", "product")]:
        history = _amount_history(data, key, prefix)
        enriched = enriched.join(
            history, on=[key, TIME], how="left", validate="m:1", maintain_order="left"
        )
    columns = [name for group in feature_groups().values() for name in group]
    return enriched.with_columns(comparison_expressions()).select(*KEYS, *columns)
