import json

import numpy as np
import polars as pl
import pytest

from fraud_detection.ablation import compare_variants, design, model_groups, score_variants
from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.day08 import reproduce, verify_scores
from fraud_detection.split import KEYS


@pytest.fixture
def raw():
    n = 400
    times = [(i // 2) * 14400 for i in range(n)]
    return pl.DataFrame(
        {
            "TransactionID": list(range(n)),
            "TransactionDT": times,
            "card1": [1, 2, 1, 3] * 100,
            "addr1": [None, 10, 10, 20] * 100,
            "D1": [t // 86400 for t in times],
            "DeviceInfo": ["D", None, "X", "D"] * 100,
            "ProductCD": ["W", "C"] * 140 + ["CAL"] * 40 + ["TEST"] * 80,
            # If Test is accidentally included, amounts and labels will fail validation.
            "TransactionAmt": [10.0, 20.0, 30.0, 15.0, 35.0] * 64 + [-1.0] * 80,
            "isFraud": [0, 0, 1, 0, 0, 0, 0, 1] * 40 + [9] * 80,
        }
    ).with_columns(pl.col("ProductCD", "DeviceInfo").cast(pl.Categorical))


def test_train_only_vocabulary_disjoint_groups_and_calibration_replay(raw, tmp_path):
    config = load_config()
    config["baseline"]["n_jobs"] = 1
    config["bootstrap"]["resamples"] = 100
    path = tmp_path / "merged.parquet"
    raw.reverse().write_parquet(path)
    config["merged_sha256"] = sha256(path)
    out = tmp_path / "run"
    result = reproduce(config, tmp_path, tmp_path, out)
    assert result["evaluation_split"] == "calibration"
    assert result["train_rows"] == 280 and result["calibration_rows"] == 40
    assert result["audit"]["feature_count"] == 58
    plan = json.loads((out / "design.json").read_text(encoding="utf-8"))
    assert plan["encoder"]["categories"]["ProductCD"] == ["C", "W"]
    assert not set(plan["encoder"]["columns"]) & {"isFraud", "TransactionID", "uid", "split"}
    assert list(plan["groups"]) == ["B2", "velocity", "deviation", "context"]
    assert [len(v) for v in plan["groups"].values()] == [0, 18, 24, 16]
    extra = [c for group in plan["groups"].values() for c in group]
    assert len(set(extra)) == 58
    pred = pl.read_parquet(out / "calibration_predictions.parquet")
    assert pred["TransactionID"].to_list() == list(range(280, 320))
    for name, cols in plan["groups"].items():
        assert result["metrics"][name]["features"] == len(plan["encoder"]["columns"]) + len(cols)
    again = reproduce(config, tmp_path, tmp_path, out, verify_only=True)
    assert result == again
    with pytest.raises(ValueError, match="original Calibration"):
        verify_scores(pred.reverse(), pred, result["metrics"])
    path = out / "models" / "context.txt"
    path.write_bytes(b"wrong model")
    with pytest.raises(ValueError, match="Model hash mismatch"):
        reproduce(config, tmp_path, tmp_path, out, verify_only=True)


def test_extra_columns_and_reordered_history_are_rejected(raw, tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        design(raw.with_columns(is_new_uid=1))
    train = raw.head(280)
    cal = raw.slice(280, 40)
    history = raw.head(320).select(KEYS).reverse()
    with pytest.raises(ValueError, match="exactly match"):
        score_variants(
            train, cal, history, design(train), load_config(), tmp_path, verify_only=False
        )


def test_cost_deltas_and_shared_threshold_against_brute_force():
    pred = pl.DataFrame(
        {
            "TransactionDT": [0, 1, 86400, 86401, 172800, 172801],
            "isFraud": [1, 0, 1, 0, 1, 0],
            "TransactionAmt": [100.0, 10.0, 80.0, 20.0, 75.0, 30.0],
            "B2": [0.8, 0.9, 0.7, 0.4, 0.6, 0.5],
            "velocity": [0.8, 0.5, 0.7, 0.4, 0.6, 0.5],
            "deviation": [0.01, 0.06, 0.02, 0.05, 0.03, 0.04],
            "context": [0.8, 0.9, 0.7, 0.4, 0.6, 0.5],
        }
    )
    results = compare_variants(pred, load_config(), 10)

    def cost(name, t):
        y = pred["isFraud"].to_numpy()
        amount = pred["TransactionAmt"].to_numpy()
        block = pred[name].to_numpy() >= t
        return np.where(y, np.where(block, 0, amount), np.where(block, 5 + 0.15 * amount, 0)).sum()

    ref = results["B2"]
    for name in model_groups():
        m = results[name]
        minimum = min(cost(name, t) for t in [0, *pred[name], 1])
        assert m["cost"]["total"] == pytest.approx(minimum)
        assert m["savings"] == pytest.approx(ref["cost"]["total"] - minimum)
        assert m["cost_at_b2_threshold"] == pytest.approx(cost(name, ref["threshold"]))
    assert results["velocity"]["savings"] > 0
    assert results["deviation"]["savings"] < 0
    assert results["context"]["savings_ci"] == {"low": 0, "high": 0}
