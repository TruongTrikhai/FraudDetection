"""Paired time-block bootstrap for two fixed policies on the same transactions."""

import numpy as np
import polars as pl


def paired_block_bootstrap(
    timestamps,
    reference_loss,
    candidate_loss,
    *,
    block_seconds: int,
    resamples: int,
    confidence: float,
    seed: int,
) -> tuple[dict, pl.DataFrame]:
    """Resample whole occupied blocks. Report losses standardized to original volume.

    Each draw samples the same time blocks for both policies, with replacement.
    The point estimate uses the original sample. Intervals are percentile intervals
    for the fixed policies, conditional on their selection.
    """
    t = np.asarray(timestamps)
    if t.ndim != 1 or not t.size or t.dtype.kind not in "iu" or (t[1:] < t[:-1]).any():
        raise ValueError("Expected sorted integer timestamps in seconds")
    if type(block_seconds) is not int or block_seconds < 1:
        raise ValueError("block_seconds must be a positive integer")
    if type(resamples) is not int or resamples < 2 or not 0 < confidence < 1:
        raise ValueError("Expected at least two resamples and confidence in (0, 1)")
    reference = np.asarray(reference_loss, dtype=np.float64)
    candidate = np.asarray(candidate_loss, dtype=np.float64)
    for loss in (reference, candidate):
        if loss.shape != t.shape or not np.isfinite(loss).all() or (loss < 0).any():
            raise ValueError("Expected one finite non-negative loss per transaction")

    # Relative to the first event, so transactions at a boundary start the next block.
    relative = t.astype(np.int64) - int(t[0])
    bins = relative // block_seconds
    starts = np.r_[0, np.flatnonzero(bins[1:] != bins[:-1]) + 1]
    k = len(starts)
    if k < 2:
        raise ValueError("Need at least two occupied time blocks")
    sizes = np.diff(np.r_[starts, len(t)])
    ref_totals = np.add.reduceat(reference, starts)
    cand_totals = np.add.reduceat(candidate, starts)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, k, size=(resamples, k))
    # Blocks can differ in volume. Estimate mean loss per transaction, then
    # scale each sample to the original number of transactions.
    scale = len(t) / sizes[sampled].sum(axis=1)
    ref = ref_totals[sampled].sum(axis=1) * scale
    cand = cand_totals[sampled].sum(axis=1) * scale
    draws = pl.DataFrame({"reference": ref, "candidate": cand, "savings": ref - cand})
    tail = (1 - confidence) / 2
    intervals = {}
    for name in draws.columns:
        low, high = np.quantile(draws[name].to_numpy(), [tail, 1 - tail])
        intervals[name] = {"low": float(low), "high": float(high)}
    return {
        "seed": seed,
        "block_seconds": block_seconds,
        "blocks": k,
        "first_second": int(t[0]),
        "last_second": int(t[-1]),
        "last_block_rows": int(sizes[-1]),
        "resamples": resamples,
        "confidence": confidence,
        "intervals": intervals,
    }, draws
