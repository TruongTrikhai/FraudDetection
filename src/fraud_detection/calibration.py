"""Forward validation for probability calibration. All slices are inside Calibration."""

import numpy as np
import polars as pl

METHODS = ("raw", "platt", "isotonic")


def validate(scores, labels):
    x, y = np.asarray(scores, dtype=float), np.asarray(labels)
    if x.ndim != 1 or x.shape != y.shape or not x.size or not ((x >= 0) & (x <= 1)).all():
        raise ValueError("Expected equally sized probability and target vectors")
    if not np.isin(y, [0, 1]).all() or y.min() == y.max():
        raise ValueError("Need both binary classes")
    return x, y.astype(float)


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def platt_targets(y):
    pos = float(y.sum())
    return (pos + 1) / (pos + 2), 1 / (len(y) - pos + 2)


def apply_calibrator(model, scores):
    """Apply a JSON model on CPU, including clipping beyond the fitted score range."""
    s = np.asarray(scores, dtype=float)
    if not ((s >= 0) & (s <= 1)).all():
        raise ValueError("Invalid raw probability")
    method = model["method"]
    if method == "raw":
        return s
    if method == "platt":
        z = model["slope"] * logit(s) + model["intercept"]
        result = np.exp(-np.logaddexp(0, -z))
    elif method == "isotonic":
        x, p = np.asarray(model["x"]), np.asarray(model["p"])
        if (
            not len(x)
            or x.shape != p.shape
            or not np.all(np.diff(x) > 0)
            or not np.all(np.diff(p) >= 0)
            or not ((x >= 0) & (x <= 1) & (p >= 0) & (p <= 1)).all()
        ):
            raise ValueError("Invalid isotonic knots")
        result = np.interp(s, x, p)
    else:
        raise ValueError("Unknown calibration method")
    if not np.isfinite(result).all():
        raise ValueError("Non-finite calibrated probability")
    return result


def verify_fit(model, scores, labels):
    """Independently check optimality from fit rows without training another calibrator."""
    x, y = validate(scores, labels)
    method = model["method"]
    p = apply_calibrator(model, x)
    if method == "isotonic":
        order = np.argsort(x, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(x[order])), len(x) - 1]
        # Residual sums must be nonnegative at all distinct scores and zero
        # at every strict increase of the fitted probability (KKT conditions).
        residual = np.cumsum((y - p)[order])[ends]
        levels = p[order][ends]
        boundary = np.r_[np.diff(levels) > 0, True]
        if residual.min() < -1e-7 or np.max(np.abs(residual[boundary])) > 1e-7:
            raise ValueError("Isotonic optimality check failed")
        change = np.flatnonzero(np.diff(p[order]))
        knots = np.unique(x[order][np.r_[0, change, change + 1, len(x) - 1]])
        if not np.array_equal(knots, model["x"]):
            raise ValueError("Isotonic plateau endpoints changed")
    elif method == "platt":
        hi, lo = platt_targets(y)
        error = p - np.where(y, hi, lo)
        if max(abs(error.mean()), abs(np.mean(error * logit(x)))) > 1e-9:
            raise ValueError("Platt optimality check failed")


def windows(times):
    times = np.asarray(times)
    if times.ndim != 1 or len(times) < 5 or np.any(times[1:] < times[:-1]):
        raise ValueError("Expected chronological Calibration rows")
    cuts = [int(np.searchsorted(times, times[len(times) * i // 5])) for i in (2, 3, 4)]
    cuts.append(len(times))
    if cuts[0] == 0 or any(np.diff(cuts) <= 0):
        raise ValueError("Insufficient distinct seconds for three evaluation windows")
    return list(zip(cuts[:-1], cuts[1:], strict=True))


def reliability(scores, labels, bins=10):
    """Fixed-width bins, left closed, with score 1 included in the final bin."""
    x, y = validate(scores, labels)
    edges = np.arange(bins + 1) / bins
    index = np.searchsorted(edges[1:-1], x, side="right")
    counts = np.bincount(index, minlength=bins)
    positive = np.bincount(index, weights=y, minlength=bins)
    expected = np.bincount(index, weights=x, minlength=bins)
    rows = []
    for j, n in enumerate(counts):
        rows.append(
            {
                "bin": j,
                "start": float(edges[j]),
                "end": float(edges[j + 1]),
                "rows": int(n),
                "frauds": int(positive[j]),
                "mean_p": float(expected[j] / n) if n else None,
                "rate": float(positive[j] / n) if n else None,
            }
        )
    return {
        "brier": float(np.mean((x - y) ** 2)),
        "ece": float(np.abs(positive - expected).sum() / len(x)),
    }, rows


def compare(frame: pl.DataFrame, fit=None, saved=None):
    """Use a GPU fit function or replay the exact JSON parameters on each held-out block."""
    if (fit is None) == (saved is None):
        raise ValueError("Choose training or replay")
    times = frame["TransactionDT"].to_numpy()
    x, y = validate(frame["lightgbm"].to_numpy(), frame["isFraud"].to_numpy())
    folds = windows(times)
    blocks = []
    history = []
    for i, (start, end) in enumerate(folds, 1):
        part = (
            frame[start:end].with_columns(fold=pl.lit(i), raw=pl.col("lightgbm")).drop("lightgbm")
        )
        record = {
            "fold": i,
            "fit_rows": start,
            "fit_last_second": int(times[start - 1]),
            "eval_start": int(times[start]),
            "eval_end": int(times[end - 1]),
            "rows": end - start,
            "frauds": int(y[start:end].sum()),
            "models": {},
            "metrics": {},
        }
        for name in METHODS:
            if name != "raw":
                model = (
                    fit(name, x[:start], y[:start])
                    if fit
                    else saved["folds"][i - 1]["models"][name]
                )
                if model["method"] != name:
                    raise ValueError("Wrong fold calibrator")
                verify_fit(model, x[:start], y[:start])
                record["models"][name] = model
                part = part.with_columns(pl.Series(name, apply_calibrator(model, x[start:end])))
            record["metrics"][name] = reliability(part[name], y[start:end])[0]
        history.append(record)
        blocks.append(part)
    oof = pl.concat(blocks)
    metrics = {}
    diagram = {}
    for name in METHODS:
        metrics[name], diagram[name] = reliability(oof[name], oof["isFraud"])
        for n in (20, 50):
            metrics[name][f"ece_{n}"] = reliability(oof[name], oof["isFraud"], n)[0]["ece"]
    winner = min(METHODS, key=lambda name: (metrics[name]["brier"], metrics[name]["ece"]))
    if winner == "raw":
        final = {"method": "raw"}
    else:
        final = fit(winner, x, y) if fit else saved["final"]
        if final["method"] != winner:
            raise ValueError("Final method differs from the out-of-fold selection")
        verify_fit(final, x, y)
    return {
        "folds": history,
        "winner": winner,
        "final": final,
        "metrics": metrics,
        "diagram": diagram,
        "warmup_rows": folds[0][0],
        "evaluated_rows": len(oof),
        "evaluated_frauds": int(oof["isFraud"].sum()),
    }, oof
