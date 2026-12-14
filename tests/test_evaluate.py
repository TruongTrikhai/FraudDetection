import numpy as np
import pytest

from fraud_detection.config import load_config
from fraud_detection.evaluate import evaluate, recall_at_fpr, total_cost

CM = load_config()["cost_matrix"]


def test_known_metrics_and_equality_at_threshold():
    result = evaluate(
        [1, 0, 1, 0],
        [0.9, 0.5, 0.4, 0.2],
        [100, 20, 80, 300],
        CM,
        threshold=0.5,
        max_fpr=0.01,
    )
    assert result["pr_auc"] == pytest.approx(19 / 24)
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["brier"] == pytest.approx(0.165)
    assert [result[k] for k in ("tp", "fp", "fn", "tn")] == [1, 1, 1, 1]
    assert result["recall"] == result["fpr"] == 0.5
    assert result["recall_at_fpr"] == 0.5
    assert result["achieved_fpr"] == 0.0
    assert result["cost"] == {"tp": 0, "fp": 8, "fn": 80, "tn": 0, "total": 88}


def test_fixed_fpr_respects_ties_and_exact_boundary():
    y, scores = [1, 0, 1, 0], [0.9, 0.9, 0.8, 0.1]
    assert recall_at_fpr(y, scores, 0.49) == (0.0, 0.0)
    assert recall_at_fpr(y, scores, 0.5) == (1.0, 0.5)
    assert recall_at_fpr(y, scores, 1.0) == (1.0, 0.5)


def test_cost_uses_each_amount_and_all_matrix_terms():
    costs = dict(CM, true_positive=1, true_negative=2, false_negative_amount_rate=0.5)
    assert total_cost([0, 1, 1, 0], [1, 0, 1, 0], [200, 30, 99, 10], costs) == 53
    assert total_cost([0, 0], [1, 1], [0, 100], CM) == 25
    assert total_cost([1, 1], [0, 0], [0, 100], CM) == 100


@pytest.mark.parametrize(
    ("y", "scores", "amounts"),
    [
        ([0, 0], [0, 1], [10, 10]),
        ([1, 2], [0, 1], [10, 10]),
        ([0, 1], [0, np.nan], [10, 10]),
        ([0, 1], [0, 1.1], [10, 10]),
        ([0, 1], [0], [10, 10]),
        ([0, 1], [0, 1], [10, -1]),
        ([0, 1], [0, 1], [10, np.inf]),
        ([0, 1], [0, 1], [10]),
    ],
)
def test_invalid_metrics(y, scores, amounts):
    with pytest.raises(ValueError):
        evaluate(y, scores, amounts, CM, threshold=0.5, max_fpr=0.01)
