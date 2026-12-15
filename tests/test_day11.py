import hashlib
import json

import numpy as np
import polars as pl
import pytest

from app import day11
from app.decision_engine import decide
from fraud_detection.config import load_config
from fraud_detection.decision_eval import compare_policies, forward_platt


def sample():
    return pl.DataFrame(
        {
            "TransactionID": np.arange(20),
            "TransactionDT": np.arange(20) * 43200,
            "TransactionAmt": [1.0, 200.0, 100.0, 1.0] * 5,
            "isFraud": [0, 1] * 10,
            "lightgbm": [0.5] * 20,
        }
    )


class KnownFits:
    """Analytic solution for balanced prefixes with identical raw scores."""

    device = "fixture"

    def __init__(self):
        self.lengths = []

    def fit(self, method, x, y):
        assert method == "platt"
        assert len(x) == len(y) and y.mean() == 0.5
        self.lengths.append(len(y))
        return {"method": "platt", "slope": 0.0, "intercept": 0.0}


def test_forward_only_and_no_final_model():
    trainer = KnownFits()
    p, fold, models = forward_platt(sample(), trainer=trainer)
    assert trainer.lengths == [8, 12, 16]
    np.testing.assert_array_equal(fold, [0] * 8 + [1] * 4 + [2] * 4 + [3] * 4)
    np.testing.assert_array_equal(p, np.full(20, 0.5))
    with pytest.raises(ValueError, match="number"):
        forward_platt(sample(), saved=models + [models[-1]])
    models[0]["intercept"] += 1
    with pytest.raises(ValueError, match="optimality"):
        forward_platt(sample(), saved=models)


def test_fixed_threshold_uses_only_prefix_and_costs_use_only_later_rows():
    data = sample()
    config = load_config()
    p = np.tile([0.2, 0.8], 10)
    fold = np.repeat([0, 1, 2, 3], [8, 4, 4, 4])
    blocks = decide(p, data["TransactionAmt"], config["cost_matrix"]) == "BLOCK"
    result, (m2, m3, ref, cand) = compare_policies(data, p, fold, blocks, config)
    assert result["threshold"] == 0.5
    assert result["m2"]["cost"]["total"] == 0
    assert result["m3"]["cost"]["fp"] == 60
    assert result["m3"]["cost"]["fn"] == 3
    assert result["savings"] == -63
    assert result["changed_to_block"] == result["changed_to_approve"] == 3
    assert sum(f["savings"] for f in result["folds"]) == result["savings"]
    assert len(m2) == len(m3) == len(ref) == len(cand) == 12
    # Make the entire evaluation period favor a different cutoff.
    changed = data.with_columns(
        isFraud=pl.when(pl.col("TransactionID") < 8)
        .then(pl.col("isFraud"))
        .otherwise(1 - pl.col("isFraud"))
    )
    other, (new_m2, new_m3, _, _) = compare_policies(changed, p, fold, blocks, config)
    assert other["threshold"] == result["threshold"]
    assert other["savings"] != result["savings"]
    np.testing.assert_array_equal(m2, new_m2)
    np.testing.assert_array_equal(m3, new_m3)


def test_reject_changed_forward_scores():
    with pytest.raises(ValueError, match="version 16"):
        day11.evaluate(sample(), load_config(), trainer=KnownFits())


def test_replay_preserves_rows_and_detects_changes(tmp_path, monkeypatch):
    # The production digest is for the private V16 output, not this fixture.
    digest = hashlib.sha256(np.full(12, 5_000_000_000, dtype="<i8").tobytes()).hexdigest()
    monkeypatch.setattr(day11, "PLATT_V16", digest)
    data, config = sample(), load_config()
    result = day11.run(data, config, tmp_path, trainer=KnownFits())
    assert day11.run(data, config, tmp_path) == result
    table = tmp_path / "decisions.parquet"
    assert pl.read_parquet(table)["TransactionID"].to_list() == list(range(8, 20))
    report = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "M2" in report and "M3" in report
    result["platt"]["threshold"] = 0.7
    (tmp_path / "metrics.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="metrics mismatch"):
        day11.run(data, config, tmp_path)
    table.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Hash mismatch"):
        day11.run(data, config, tmp_path)
