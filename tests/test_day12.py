import hashlib
import json
from itertools import product

import numpy as np
import polars as pl
import pytest

from app import day11, day12
from fraud_detection.config import load_config
from fraud_detection.evaluate import action_costs
from fraud_detection.sensitivity import simulation_loss


@pytest.fixture
def experiment(monkeypatch):
    # Equal scores and balanced prefixes give an exact constant Platt solution.
    data = pl.DataFrame(
        {
            "TransactionID": np.arange(20),
            "TransactionDT": np.arange(20) * 43200,
            "TransactionAmt": np.full(20, 10.0),
            "isFraud": [0, 1] * 10,
            "lightgbm": np.full(20, 0.5),
        }
    )

    class Fits:
        device = "fixture"

        def fit(self, method, x, y):
            assert method == "platt" and len(x) in (8, 12, 16) and y.mean() == 0.5
            return {"method": method, "slope": 0.0, "intercept": 0.0}

    digest = hashlib.sha256(np.full(12, 5_000_000_000, dtype="<i8").tobytes()).hexdigest()
    monkeypatch.setattr(day11, "PLATT_V16", digest)
    config = load_config()
    config["bootstrap"]["resamples"] = 30
    return data, config, Fits()


def test_simulated_cost_uses_actual_labels_and_charges_only_step_up():
    cm = load_config()["cost_matrix"]
    approve, block = action_costs([1, 0] * 3, [100] * 6, cm)
    actions = np.repeat(["APPROVE", "BLOCK", "STEP_UP"], 2)
    su = {"c_su": 1, "r": 0.7, "a": 0.05}
    loss = simulation_loss(actions, approve, block, su)
    np.testing.assert_allclose(loss, [100, 0, 0, 20, 31, 2])
    with pytest.raises(ValueError, match="one action"):
        simulation_loss(actions[:-1], approve, block, su)
    with pytest.raises(ValueError, match="Unknown"):
        simulation_loss(np.array(["BAD"] * 6), approve, block, su)


def test_grid_has_all_combinations_and_reproduces_central_policy(experiment):
    data, config, fit = experiment
    result, decisions = day12.evaluate(data, config, trainer=fit)
    assert decisions["TransactionID"].to_list() == list(range(8, 20))
    assert result["simulation"] is True
    grid = result["grid"]
    keys = [(v["base"], v["margin"], v["r"]) for v in grid]
    assert len(keys) == 27
    assert set(keys) == set(product([2, 5, 10], [0.1, 0.15, 0.2], [0.5, 0.7, 0.9]))
    central = grid[keys.index((5, 0.15, 0.7))]
    b = result["baseline"]
    for k in ("threshold_m2", "m2", "m3", "m4", "step_up", "savings", "low", "high"):
        assert central[k] == pytest.approx(b[k])
    assert central["frozen_savings"] == b["savings"]
    assert sum(b["cost"].values()) == pytest.approx(b["m4"])
    assert sum(x["savings"] for x in b["folds"]) == pytest.approx(b["savings"])
    assert b["step_up"] == 12 and b["step_up_frauds"] == b["step_up_legitimate"] == 6
    assert b["m3"] == 6 * 6.5 and b["m4"] == pytest.approx(6 * (4 + 1.325))
    # At r=50%, the adapted policy blocks, the frozen policy still challenges.
    low = grid[keys.index((5, 0.15, 0.5))]
    assert low["step_up"] == 0 and low["savings"] == 0
    assert low["frozen_savings"] < 0


@pytest.mark.parametrize("key", ["r", "a", "c_su"])
def test_each_break_even_point_matches_m3_with_frozen_actions(experiment, key):
    data, config, fit = experiment
    result, table = day12.evaluate(data, config, trainer=fit)
    b = result["baseline"]
    zero = b["break_even_fee" if key == "c_su" else f"break_even_{key}"]
    approve, block = action_costs(table["isFraud"], table["TransactionAmt"], config["cost_matrix"])
    step = config["step_up"] | {key: zero}
    losses = simulation_loss(table["m4_action"].to_numpy(), approve, block, step)
    assert losses.sum() == pytest.approx(b["m3"])


def test_never_challenge_has_no_break_even_point(experiment):
    data, config, fit = experiment
    config["step_up"]["c_su"] = 1e6
    result, _ = day12.evaluate(data, config, trainer=fit)
    b = result["baseline"]
    assert b["step_up"] == 0
    assert b["break_even_r"] is b["break_even_fee"] is b["break_even_a"] is None
    assert b["m4"] == b["m3"]


def test_future_label_changes_affect_loss_but_not_actions(experiment):
    data, config, fit = experiment
    first, table = day12.evaluate(data, config, trainer=fit)
    changed = data.with_columns(
        isFraud=pl.when(pl.col("TransactionID") == 19).then(0).otherwise(pl.col("isFraud"))
    )
    other, new_table = day12.evaluate(changed, config, saved=first["platt_models"])
    assert table["m4_action"].equals(new_table["m4_action"])
    assert first["baseline"]["m4"] != other["baseline"]["m4"]
    for a, b in zip(first["grid"], other["grid"], strict=True):
        assert a["threshold_m2"] == b["threshold_m2"]
        assert a["step_up"] == b["step_up"]


def test_replay_and_tampering(experiment, tmp_path):
    data, config, fit = experiment
    result = day12.run(data, config, tmp_path, trainer=fit)
    assert day12.run(data, config, tmp_path) == result
    doc = (tmp_path / "sensitivity.md").read_text(encoding="utf-8")
    assert "STEP_UP là mô phỏng" in doc and "27" in doc
    result["grid"][-1]["savings"] += 1
    (tmp_path / "metrics.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        day12.run(data, config, tmp_path)
    (tmp_path / "sensitivity.csv").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Hash mismatch"):
        day12.run(data, config, tmp_path)
