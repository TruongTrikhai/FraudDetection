import numpy as np
import pytest

from app.decision_engine import decide, dynamic_threshold
from fraud_detection.config import load_config


@pytest.mark.parametrize(("amount", "expected"), [(10, 6.5 / 16.5), (2000, 305 / 2305)])
def test_break_even(amount, expected):
    assert dynamic_threshold(amount) == pytest.approx(expected)
    assert decide(expected, amount) == "BLOCK"
    assert decide(np.nextafter(expected, 0), amount) == "APPROVE"


def test_batch_decisions():
    amount = np.array([0, 10, 2000, 1000000], dtype=np.float32)
    threshold = dynamic_threshold(amount)
    assert threshold.dtype == np.float64
    assert threshold[0] == 1
    assert np.all(np.diff(threshold) < 0)
    assert threshold[-1] > 0.15 / 1.15
    assert decide([0, 0.2, 0.2, 1], amount).tolist() == ["APPROVE", "APPROVE", "BLOCK", "BLOCK"]


def test_minimizes_expected_loss_with_changed_costs():
    rng = np.random.default_rng(42)
    a, p = rng.uniform(0, 4000, 1000), rng.random(1000)
    cm = dict(load_config()["cost_matrix"], false_positive_base=10, false_negative_amount_rate=0.8)
    block = (1 - p) * (10 + 0.15 * a)
    approve = p * 0.8 * a
    np.testing.assert_array_equal(decide(p, a, cm) == "BLOCK", block <= approve)


@pytest.mark.parametrize("amount", [-1, np.nan, np.inf, [], [[100]]])
def test_reject_invalid_amounts(amount):
    with pytest.raises(ValueError):
        dynamic_threshold(amount)


@pytest.mark.parametrize("p", [-0.1, 1.1, np.nan, np.inf, [0.2], [0.2, 0.3]])
def test_reject_invalid_probability_or_broadcast(p):
    with pytest.raises(ValueError):
        decide(p, 100)


@pytest.mark.parametrize(
    "change",
    [
        {"true_positive": 1},
        {"true_negative": 3},
        {"false_positive_base": 0},
        {"false_negative_amount_rate": -1},
        {"false_positive_amount_rate": np.inf},
    ],
)
def test_reject_unsupported_costs(change):
    with pytest.raises(ValueError):
        dynamic_threshold(0, load_config()["cost_matrix"] | change)
