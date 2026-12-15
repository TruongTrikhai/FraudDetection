import json

import numpy as np
import polars as pl
import pytest

from fraud_detection.calibration import (
    METHODS,
    apply_calibrator,
    compare,
    logit,
    platt_targets,
    reliability,
    verify_fit,
    windows,
)
from fraud_detection.config import load_config
from fraud_detection.day10 import load_calibration, run


def sample():
    n = 200
    return pl.DataFrame(
        {
            "TransactionDT": np.arange(n) // 2 * 3600,
            "TransactionID": np.arange(n),
            "TransactionAmt": np.ones(n),
            "isFraud": [0, 0, 1, 1, 0, 0, 0, 1] * 25,
            "lightgbm": [0.1, 0.8] * 100,
        }
    )


class TwoScores:
    """Exact reference for synthetic samples containing only two raw scores."""

    device = "synthetic"

    def __init__(self):
        self.seen = []

    def fit(self, method, scores, labels):
        self.seen.append((method, len(scores)))
        lo, hi = np.unique(scores)
        means = [labels[scores == v].mean() for v in (lo, hi)]
        assert means[0] < means[1]
        if method == "isotonic":
            return {"method": method, "x": [float(lo), float(hi)], "p": list(map(float, means))}
        pos, neg = platt_targets(labels)
        a, b = logit(np.array(means) * (pos - neg) + neg)
        slope = (b - a) / (logit(hi) - logit(lo))
        return {"method": method, "slope": float(slope), "intercept": float(a - slope * logit(lo))}


def test_windows_keep_seconds_and_are_disjoint():
    t = np.arange(107) // 3
    spans = windows(t)
    for a, b in spans:
        assert t[a - 1] < t[a]
        assert b == len(t) or t[b - 1] < t[b]
    assert spans[0][1] == spans[1][0] and spans[1][1] == spans[2][0]
    assert spans[-1][1] == len(t)
    with pytest.raises(ValueError, match="chronological"):
        windows(t[::-1])
    with pytest.raises(ValueError, match="seconds"):
        windows(np.zeros(20))


def test_forward_predictions_never_fit_the_rows_being_scored():
    data = sample()
    ref = TwoScores()
    result, oof = compare(data, fit=ref.fit)
    assert result["winner"] == "isotonic"
    assert ref.seen == [(k, n) for n in [80, 120, 160] for k in METHODS[1:]] + [("isotonic", 200)]
    assert oof["TransactionID"].to_list() == list(range(80, 200))
    assert len(oof) == result["evaluated_rows"] == 120
    assert result["metrics"]["isotonic"]["brier"] == pytest.approx(0.21875)
    # Reverse labels in the final scoring block. No held-out prediction may change.
    changed = data.with_columns(
        pl.when(pl.col("TransactionID") >= 160)
        .then(1 - pl.col("isFraud"))
        .otherwise(pl.col("isFraud"))
        .alias("isFraud")
    )
    _, again = compare(changed, fit=TwoScores().fit)
    assert again.select(*METHODS).equals(oof.select(*METHODS))
    assert compare(data, saved=result)[1].equals(oof)


def test_score_bins_include_boundaries_empty_bins_and_one():
    m, bins = reliability([0, 0.1, 0.3, 0.3, 1], [0, 0, 1, 0, 1])
    assert [b["rows"] for b in bins] == [1, 1, 0, 2, 0, 0, 0, 0, 0, 1]
    assert bins[2]["mean_p"] is None and bins[2]["rate"] is None
    assert m["ece"] == pytest.approx((0.1 + abs(0.6 - 1)) / 5)
    assert m["brier"] == pytest.approx((0.01 + 0.49 + 0.09) / 5)


def test_knots_ties_clipping_and_platt_optimality():
    iso = {"method": "isotonic", "x": [0.2, 0.6], "p": [0.5, 1.0]}
    verify_fit(iso, [0.2, 0.2, 0.6], [1, 0, 1])
    np.testing.assert_allclose(apply_calibrator(iso, [0, 0.4, 1]), [0.5, 0.75, 1])
    with pytest.raises(ValueError, match="optimality"):
        verify_fit({**iso, "p": [0.25, 1.0]}, [0.2, 0.2, 0.6], [1, 0, 1])
    with pytest.raises(ValueError, match="knots"):
        apply_calibrator({**iso, "x": [0.6, 0.2]}, [0.5])
    platt = {"method": "platt", "slope": 0.0, "intercept": 0.0}
    verify_fit(platt, [0.25, 0.25], [0, 1])
    with pytest.raises(ValueError, match="optimality"):
        verify_fit(platt, [0.1, 0.8], [0, 1])
    assert np.isfinite(apply_calibrator({**platt, "slope": 1}, [0, 1])).all()


@pytest.mark.parametrize(
    "scores,labels",
    [
        ([0.3, 0.4], [0, 0]),
        ([0.3, -0.1], [0, 1]),
        ([0.1, np.nan], [1, 0]),
        ([0.2, 0.9], [1]),
        ([0.2, 0.9], [1, 9]),
    ],
)
def test_invalid_inputs(scores, labels):
    with pytest.raises(ValueError):
        reliability(scores, labels)


def test_replay_rejects_tampering_and_unverified_day09(tmp_path):
    settings = load_config()
    settings["bootstrap"]["resamples"] = 100
    data = sample()
    original = run(data, settings, tmp_path, trainer=TwoScores())
    assert run(data, settings, tmp_path) == original
    metrics = tmp_path / "metrics.json"
    bad = json.loads(metrics.read_text(encoding="utf-8"))
    bad["metrics"]["raw"]["ece"] += 0.01
    metrics.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Metrics"):
        run(data, settings, tmp_path)
    (tmp_path / "calibrator.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Hash mismatch"):
        run(data, settings, tmp_path)
    data.write_parquet(tmp_path / "calibration_predictions.parquet")
    (tmp_path / "locked_params.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="version 14"):
        load_calibration(tmp_path, settings, tmp_path, tmp_path)
