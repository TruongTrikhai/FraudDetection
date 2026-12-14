import numpy as np
import pytest

from fraud_detection.config import load_config
from fraud_detection.evaluate import total_cost
from fraud_detection.threshold import select_threshold, threshold_curve

CM = load_config()["cost_matrix"]


def test_search_matches_brute_force_and_never_splits_ties():
    rng = np.random.default_rng(19)
    for _ in range(20):
        scores = rng.integers(0, 11, 80) / 10
        y = rng.integers(0, 2, 80)
        a = rng.uniform(0, 300, 80)
        cm = dict(CM, true_positive=3.0, true_negative=1.0)
        curve = threshold_curve(y, scores, a, cm)
        expected = {tuple(scores >= t) for t in np.r_[0, scores, 1]}
        actual = set()
        for t, blocked, cost in curve.iter_rows():
            decisions = scores >= t
            actual.add(tuple(decisions))
            assert decisions.sum() == blocked
            assert cost == pytest.approx(total_cost(y, decisions, a, cm))
        assert actual == expected
        assert len(actual) == len(curve)
        best = select_threshold(curve)
        assert total_cost(y, scores >= best, a, cm) == pytest.approx(
            min(total_cost(y, d, a, cm) for d in expected)
        )


@pytest.mark.parametrize(("fraud_amount", "best"), [(4, 1), (5, 1), (6, 0)])
def test_allow_all_tied_optimum_and_block_all(fraud_amount, best):
    curve = threshold_curve([0, 1], [0.6, 0.6], [0, fraud_amount], CM)
    assert curve["blocked"].to_list() == [0, 2]
    assert select_threshold(curve) == best


def test_gap_midpoint_and_adjacent_float_boundary():
    assert select_threshold(threshold_curve([0, 1], [0.1, 0.3], [25, 100], CM)) == 0.2
    high = np.nextafter(0.5, 1)
    assert select_threshold(threshold_curve([0, 1], [0.5, high], [25, 100], CM)) == high
    curve = threshold_curve([0, 1], [0, 1], [1, 20], CM)
    assert curve["blocked"].to_list() == [1, 2]
    assert select_threshold(curve) == 0.5
