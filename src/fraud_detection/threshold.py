"""Exact fixed-threshold search on one calibration slice."""

import numpy as np
import polars as pl

from fraud_detection.evaluate import _scores, action_costs


def threshold_curve(y_true, probabilities, amounts, cost_matrix: dict) -> pl.DataFrame:
    """Enumerate each attainable decision set for score >= t, 0 <= t <= 1, in O(n log n)."""
    y, scores = _scores(y_true, probabilities)
    approve, block = action_costs(y, amounts, cost_matrix)
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    n = len(scores)
    # A split between rows is possible only if the adjacent scores differ.
    counts = np.r_[np.flatnonzero(scores[:-1] != scores[1:]) + 1, n]
    if scores[0] < 1:
        counts = np.r_[0, counts]

    # Use the centre of each gap for stability across machines. For adjacent
    # floats the lower endpoint is excluded, while the upper endpoint is valid.
    upper = np.r_[1.0, scores][counts]
    lower = np.r_[scores, 0.0][counts]
    midpoint = lower + (upper - lower) / 2
    thresholds = np.where(midpoint > lower, midpoint, upper)
    thresholds[counts == 0] = 1.0
    thresholds[counts == n] = 0.0

    prefix = np.r_[0.0, np.cumsum(block[order])]
    suffix = np.r_[np.cumsum(approve[order][::-1])[::-1], 0.0]
    return pl.DataFrame(
        {
            "threshold": thresholds,
            "blocked": counts,
            "cost": prefix[counts] + suffix[counts],
        }
    )


def select_threshold(curve: pl.DataFrame) -> float:
    """On equal costs, prefer fewer blocked transactions (first minimum)."""
    return float(curve[curve["cost"].arg_min(), "threshold"])
