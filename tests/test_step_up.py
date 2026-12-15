import numpy as np
import pytest
import yaml

from app.decision_engine import decide, decide_three, dynamic_threshold, expected_costs
from fraud_detection.config import load_config


def test_default_expected_losses_and_three_regions():
    costs = expected_costs(0.2, 100)
    assert costs == pytest.approx({"APPROVE": 20, "STEP_UP": 7.8, "BLOCK": 16})
    assert decide_three(0.2, 100) == "STEP_UP"
    assert decide_three([0, 0.2, 1], [100, 100, 100]).tolist() == ["APPROVE", "STEP_UP", "BLOCK"]


def test_step_up_charges_every_attempt_including_failures():
    su = {"c_su": 2.5, "r": 0.7, "a": 0.1}
    costs = expected_costs([0, 1], [100, 100], step_up=su)
    np.testing.assert_allclose(costs["STEP_UP"], [2.5 + 0.1 * 20, 2.5 + 0.3 * 100])


def test_perfect_verification_and_ties():
    free = {"c_su": 0, "r": 1, "a": 0}
    assert decide_three(0.2, 100, step_up=free) == "STEP_UP"
    assert decide_three(0, 100, step_up=free) == "APPROVE"
    assert decide_three(1, 100, step_up=free) == "BLOCK"
    assert decide_three(0.5, 0, step_up=free) == "APPROVE"
    assert decide_three(0.25, 8, step_up=free | {"c_su": 2}) == "APPROVE"
    assert decide_three(0.75, 100, step_up=free | {"c_su": 5}) == "BLOCK"


def test_useless_verification_reproduces_m3_even_at_threshold():
    a = np.geomspace(0.01, 1e6, 317)
    p = dynamic_threshold(a)
    for step in ({"c_su": 0, "r": 0, "a": 0}, {"c_su": 1e9, "r": 1, "a": 0}):
        np.testing.assert_array_equal(decide_three(p, a, step_up=step), decide(p, a))


def test_custom_costs_and_pointwise_minimum():
    rng = np.random.default_rng(42)
    a, p = rng.uniform(0, 2000, 500), rng.uniform(0, 1, 500)
    cm = load_config()["cost_matrix"] | {
        "false_positive_base": 2,
        "false_positive_amount_rate": 0.2,
    }
    step = {"c_su": 0.5, "r": 0.5, "a": 0.12}
    costs = expected_costs(p, a, cm, step)
    chosen = decide_three(p, a, cm, step)
    for action, values in costs.items():
        mask = chosen == action
        assert mask.any()
        np.testing.assert_allclose(values[mask], np.minimum.reduce(list(costs.values()))[mask])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("c_su", -0.1),
        ("c_su", np.inf),
        ("r", 1.01),
        ("a", -0.01),
        ("a", 1.1),
        ("r", np.nan),
        ("a", True),
        ("r", "0.7"),
    ],
)
def test_bad_step_up_config_is_rejected_before_scoring(tmp_path, field, value):
    config = load_config()
    config["step_up"][field] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="step_up"):
        load_config(path)
    with pytest.raises(ValueError, match="step_up"):
        decide_three(0.1, 10, step_up=config["step_up"])


@pytest.mark.parametrize(("p", "amount"), [([0.5], [10, 20]), (0.2, -1), (1.1, 10), (np.nan, 10)])
def test_reject_mismatched_or_invalid_inputs(p, amount):
    with pytest.raises(ValueError):
        decide_three(p, amount)
