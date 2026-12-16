"""Replay delayed label availability for a frozen chronological score stream."""

from collections.abc import Callable
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from fraud_detection.calibration import reliability
from fraud_detection.evaluate import ranking_metrics

DAY = 86400
WEEK = 7 * DAY
BINS = (10, 20, 50)


def performance(scores, labels, max_fpr):
    """Summarize one mature cohort, leaving undefined rankings explicitly unavailable."""
    if not len(labels):
        return None
    rate = float(labels.mean())
    mean = float(scores.mean())
    if labels.min() == labels.max():
        # With just one class, every occupied bin has the same residual sign.
        ece = {f"ece{k}": abs(mean - rate) for k in BINS}
        ranking = dict.fromkeys(("pr_auc", "average_precision", "recall_at_fpr", "achieved_fpr"))
        ranking["brier"] = float(np.mean((scores - labels) ** 2))
    else:
        ece = {f"ece{k}": reliability(scores, labels, k)[0]["ece"] for k in BINS}
        ranking = ranking_metrics(labels, scores, max_fpr=max_fpr)
        del ranking["max_fpr"]
    return {
        "frauds": int(labels.sum()),
        "rate": rate,
        "mean_p": mean,
        "bias": mean - rate,
        **ranking,
        **ece,
    }


def _bootstrap_ece(seconds, scores, labels, start, rng, draws):
    """Resample daily residual totals by bin. Recompute ECE after pooling each draw."""
    day = (seconds - start) // DAY
    counts = np.bincount(day, minlength=7)
    if (counts == 0).any():
        return None
    bins = np.searchsorted(np.arange(1, 10) / 10, scores, side="right")
    sums = np.bincount(day * 10 + bins, weights=labels - scores, minlength=70).reshape(7, 10)
    blocks = rng.integers(0, 7, size=(draws, 7))
    return np.abs(sums[blocks].sum(axis=1)).sum(axis=1) / counts[blocks].sum(axis=1)


def _compare_weeks(weeks, times, scores, labels, config):
    """Use disjoint full weeks only. Never infer deterioration from an unfinished cohort."""
    if len(weeks) < 2:
        return []
    options = config["bootstrap"]
    rng = np.random.default_rng(config["seed"])
    tail = (1 - options["confidence"]) / 2
    comparisons = []
    reference = None
    offset = 0
    for i, week in enumerate(weeks):
        if week["partial"] or not week["released"]:
            break
        start = int(times[0]) + i * WEEK
        rows = slice(offset, offset + week["eligible"])
        offset = rows.stop
        draws = _bootstrap_ece(
            times[rows], scores[rows], labels[rows], start, rng, options["resamples"]
        )
        if i == 0:
            reference = draws
            if reference is None:
                return []
            continue
        if draws is None:
            continue
        low, high = np.quantile(draws - reference, [tail, 1 - tail])
        delta = {
            key: week["metrics"][key] - weeks[0]["metrics"][key]
            for key in ("ece10", "ece20", "ece50")
        }
        comparisons.append(
            {
                "week": i + 1,
                "available_at": week["available_at"],
                "delta": delta,
                "ece10_interval": [float(low), float(high)],
                "deterioration": bool(low > 0 and min(delta.values()) > 0),
            }
        )
    return comparisons


def snapshot(
    timestamps: np.ndarray,
    read_mature: Callable[[int], pl.DataFrame],
    config: dict,
    as_of: datetime | None = None,
) -> dict:
    """Determine the eligible prefix before asking the source for scores and labels."""
    times = np.asarray(timestamps)
    if (
        times.ndim != 1
        or not times.size
        or times.dtype.kind not in "iu"
        or (times[1:] < times[:-1]).any()
    ):
        raise ValueError("Expected sorted integer transaction seconds")
    origin = datetime.fromisoformat(config["simulated_origin"])
    delay_days = config["label_delay_days"]
    if type(delay_days) is not int or delay_days < 30:
        raise ValueError("Day 20 requires at least 30 days of label delay")
    if config["bootstrap"]["block_seconds"] != DAY:
        raise ValueError("The weekly comparison requires 24-hour blocks")
    delay = delay_days * DAY
    if as_of is None:
        as_of = origin + timedelta(seconds=int(times[-1]) + delay)
    if as_of.tzinfo is not None or as_of.microsecond:
        raise ValueError("Use a simulated local timestamp with whole seconds")
    now = int((as_of - origin).total_seconds())
    cutoff = now - delay
    seen = int(np.searchsorted(times, now, side="right"))
    eligible = int(np.searchsorted(times, cutoff, side="right"))
    times = times[:seen].astype(np.int64)
    if eligible:
        frame = read_mature(eligible)
        if frame.height != eligible or not np.array_equal(
            frame["TransactionDT"].to_numpy(), times[:eligible]
        ):
            raise ValueError("Mature rows do not match the requested chronological prefix")
        scores = frame["lightgbm"].to_numpy().astype(float)
        labels = frame["isFraud"].to_numpy()
        if not np.isin(labels, [0, 1]).all() or not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("Expected binary labels and probabilities in [0, 1]")
        labels = labels.astype(float)
    else:
        scores = labels = np.empty(0, dtype=float)
    max_fpr = config["baseline"]["max_fpr"]

    def stamp(t):
        return (origin + timedelta(seconds=int(t))).isoformat()

    def cohorts(width):
        if not seen:
            return []
        stop = int(times[-1]) + 1
        result = []
        for start in range(int(times[0]), stop, width):
            end = min(start + width, stop)
            a, b = map(int, np.searchsorted(times, [start, end]))
            rows = slice(a, min(b, eligible))
            ready = max(0, rows.stop - a)
            result.append(
                {
                    "start": stamp(start),
                    "end_exclusive": stamp(end),
                    "available_at": stamp(end - 1 + delay),
                    "released": end - 1 <= cutoff,
                    "partial": end - start < width,
                    "seen": b - a,
                    "eligible": ready,
                    "pending": b - a - ready,
                    "metrics": performance(scores[rows], labels[rows], max_fpr),
                }
            )
        return result

    weeks = cohorts(WEEK)
    return {
        "split": "calibration",
        "score": "lightgbm_raw",
        "as_of": as_of.isoformat(),
        "delay_days": delay_days,
        "cutoff_inclusive": stamp(cutoff),
        "seen": seen,
        "eligible": eligible,
        "pending": seen - eligible,
        "max_fpr": max_fpr,
        "overall": performance(scores, labels, max_fpr),
        "days": cohorts(DAY),
        "weeks": weeks,
        "bootstrap": {**config["bootstrap"], "seed": config["seed"]},
        "vs_week_1": _compare_weeks(weeks, times, scores, labels, config),
    }
