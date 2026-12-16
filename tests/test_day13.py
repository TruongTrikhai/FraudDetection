"""Synthetic holdout and replay checks. Never read private competition files."""

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest

from app import day13
from fraud_detection.config import load_config
from fraud_detection.final_eval import SCORES, THRESHOLDS, measure
from fraud_detection.final_report import report
from fraud_detection.split import KEYS


@pytest.fixture
def cases():
    keys = pl.DataFrame(
        {
            "TransactionDT": np.arange(6) * 86400,
            "TransactionID": np.arange(6),
            "TransactionAmt": [100.0] * 6,
        }
    )
    scores = {k: np.array([0.0, 0.11, 0.14, 0.2, 0.5, 1.0]) for k in SCORES.values()}
    truth = keys.select(KEYS).with_columns(isFraud=pl.Series([0, 1, 0, 1, 0, 1]))
    cfg = load_config()
    cfg["bootstrap"]["resamples"] = 50
    return day13.decide_all(keys, scores, cfg), truth, cfg


def test_same_rows_fixed_thresholds_and_label_conditioned_costs(cases):
    actions, truth, cfg = cases
    assert list(SCORES) == ["B0", "B1", "B2", "M0", "M1", "M2", "M3", "M4"]
    for name, t in THRESHOLDS.items():
        np.testing.assert_array_equal(actions[name] == "BLOCK", actions[SCORES[name]] >= t)
    # At p=0.5, blocking costs 10 USD in expectation versus 16.5 for verification.
    assert actions["M4"].to_list() == ["APPROVE"] + ["STEP_UP"] * 3 + ["BLOCK"] * 2
    result, table = measure(actions, truth, cfg)
    assert result["bootstrap"]["blocks"] == 6
    np.testing.assert_allclose(table["loss_M4"], [0, 31, 2, 31, 20, 0])
    for name, row in result["policies"].items():
        assert sum(row[k] for k in ("approved", "blocked", "step_up")) == 6
        assert row["tp"] + row["fn"] + row["step_up_frauds"] == 3
        assert row["fp"] + row["tn"] + row["step_up_legitimate"] == 3
        assert row["total"] == pytest.approx(sum(row["cost"].values()))
        assert row["total"] == pytest.approx(table["loss_" + name].sum())
    for key, pair in result["comparisons"].items():
        ref, candidate = key.split("-")
        assert pair["savings"] == pytest.approx(
            table["loss_" + ref].sum() - table["loss_" + candidate].sum()
        )
        assert pair["low"] <= pair["high"]
    # Check both signs in the report without changing model choices.
    result["evaluation_split"] = "test"
    for delta, word in [(12.0, "thấp hơn"), (-2.0, "cao hơn"), (0.0, "bằng")]:
        result["comparisons"]["B2-M4"]["savings"] = delta
        assert word + " B2" in report(result)


def test_decisions_precede_labels(cases):
    actions, truth, cfg = cases
    _, a = measure(actions, truth, cfg)
    _, b = measure(actions, truth.with_columns(isFraud=1 - pl.col("isFraud")), cfg)
    assert a.select(list(SCORES)).equals(b.select(list(SCORES)))
    assert not a["loss_M4"].equals(b["loss_M4"])
    with pytest.raises(ValueError, match="exact evaluation keys"):
        measure(actions, truth.reverse(), cfg)
    with pytest.raises(ValueError, match="label-free"):
        measure(a, truth, cfg)
    with pytest.raises(ValueError, match="Duplicate"):
        measure(pl.concat([actions, actions]), pl.concat([truth, truth]), cfg)
    with pytest.raises(ValueError, match="Only M4"):
        measure(actions.with_columns(B0=pl.lit("STEP_UP")), truth, cfg)


def test_each_classifier_predicts_once_without_label(cases):
    actions, _, cfg = cases
    frame = actions.select(*KEYS, "TransactionAmt")
    models = {k: Mock() for k in ("xgboost", "default", "tuned")}
    for name, model in models.items():
        model.predict.return_value = actions[name].to_numpy()
    args = (
        models,
        {"columns": ["TransactionAmt"], "categories": {}},
        {"method": "platt", "slope": 1.1, "intercept": 0.1},
        cfg,
    )
    result = day13.predict(frame, *args)
    assert result.height == 6 and "isFraud" not in result
    with pytest.raises(ValueError, match="Label"):
        day13.predict(frame.with_columns(isFraud=pl.lit(1)), *args)
    for model in models.values():
        model.predict.assert_called_once()


def test_synthetic_holdout_is_consumed_once_and_replay_only_reads_artifacts(
    tmp_path, monkeypatch, cases
):
    actions, truth, cfg = cases
    index = pl.DataFrame(
        {
            "TransactionDT": np.arange(-2, 6) * 86400,
            "TransactionID": np.arange(-2, 6),
            "split": ["train", "calibration"] + ["test"] * 6,
        }
    )
    merged = tmp_path / "merged.parquet"
    index.drop("split").with_columns(
        isFraud=pl.Series([1, 0] + truth["isFraud"].to_list()), TransactionAmt=pl.lit(100.0)
    ).reverse().write_parquet(merged)
    monkeypatch.setattr(day13, "SIZES", {"train": 1, "calibration": 1, "test": 6})
    public = tmp_path / "published.json"
    monkeypatch.setattr(day13, "PUBLIC", public)
    for name in (*day13.FROZEN, "encoder.json", "protocol.json", "B0.ubj"):
        (tmp_path / name).write_bytes(b"fixture")

    def predictor(frame, config):
        assert frame.equals(actions.select(*KEYS, "TransactionAmt"))
        assert (tmp_path / "test.started").exists()
        return actions

    predict = Mock(side_effect=predictor)
    monkeypatch.setattr(day13, "predict", predict)
    args = (merged, index, tmp_path, (cfg,))
    with pytest.raises(ValueError, match="Rehearsal"):
        day13.evaluate_once(*args, "rehearsal")
    summary = day13.evaluate_once(*args, "cuda:0")
    assert "isFraud" not in pl.read_parquet(tmp_path / "actions.parquet").columns
    assert summary["rows"] == 6 and summary["frauds"] == 3
    with pytest.raises(FileExistsError):
        day13.evaluate_once(*args, "cuda:0")
    day13.write_json(public, summary)
    with pytest.raises(FileExistsError):
        day13.claim(tmp_path / "fresh")
    day13.replay(tmp_path, verify_only=True)
    day13.replay(tmp_path / "replay")
    assert (tmp_path / "replay" / "README.md").is_file()
    predict.assert_called_once()
    (tmp_path / "actions.parquet").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Artifact mismatch"):
        day13.replay(tmp_path, verify_only=True)
    summary["rows"] += 1
    day13.write_json(tmp_path / "metrics.json", summary)
    with pytest.raises(ValueError, match="Published"):
        day13.replay(tmp_path)


def test_marker_survives_interruption(monkeypatch, tmp_path):
    monkeypatch.setattr(day13, "PUBLIC", tmp_path / "unpublished.json")
    day13.claim(tmp_path)
    with pytest.raises(FileExistsError):
        day13.claim(tmp_path)
    assert not (tmp_path / "metrics.json").exists()


def test_gpu_required_before_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(day13.xgb, "build_info", lambda: {"USE_CUDA": False})
    with pytest.raises(RuntimeError, match="CUDA"):
        day13.train_b0(None, None, {"train_device": "gpu"}, tmp_path / "b0")
    with pytest.raises(RuntimeError, match="CUDA"):
        day13.train_b0(None, None, {"train_device": "cpu"}, tmp_path / "b0")


def test_protocol_hashes_and_no_private_inputs():
    assert day13.sha256(day13.Path("config.yaml")) == day13.CONFIG
    assert THRESHOLDS["B2"] == 0.12451023754480062
    assert THRESHOLDS["M1"] == 0.09126031740736161
    assert THRESHOLDS["M2"] == 0.16270143124744296
    if day13.PUBLIC.exists():
        data = json.loads(day13.PUBLIC.read_text(encoding="utf-8"))
        assert data["evaluation_split"] == "test"
        assert data["rows"] == day13.SIZES["test"]
        assert data["fit_device_b0"].startswith("cuda")
        assert set(data["policies"]) == set(SCORES)
        assert data["step_up_simulated"]
        assert data["step_up"] == load_config()["step_up"]
        for k, t in THRESHOLDS.items():
            assert data["policies"][k]["threshold"] == t


def test_published_cost_and_difference_intervals_match_locked_aggregates():
    data = json.loads(day13.PUBLIC.read_text(encoding="utf-8"))
    rendered = report(data)
    assert day13.PUBLIC.with_name("results.md").read_text(encoding="utf-8") == rendered

    def amounts(markdown, header):
        rows = {}
        table = markdown.split(header, 1)[1].split("\n\n", 1)[0]
        for line in table.splitlines():
            cells = [value.strip(" *+[]") for value in line.split("|")]
            if len(cells) == 8 and cells[1] in SCORES:
                assert cells[1] not in rows
                rows[cells[1]] = cells[3:7]
        assert rows.keys() == SCORES.keys()
        return rows

    published = amounts(Path("README.md").read_text(encoding="utf-8"), "| B2 minus cost |")
    original = amounts(rendered, "| B2 trừ chi phí |")
    for code, row in original.items():
        english = [
            value.translate(str.maketrans(".,−", ",.-")).replace(" đến ", " to ") for value in row
        ]
        assert published[code] == english
        policy = data["policies"][code]
        interval = policy["interval"]
        assert published[code][:2] == [
            f"{policy['total']:,.2f}",
            f"{interval['low']:,.2f} to {interval['high']:,.2f}",
        ]
        if code != "B2":
            delta = data["comparisons"]["B2-" + code]
            assert published[code][2:] == [
                f"{delta['savings']:,.2f}",
                f"{delta['low']:,.2f} to {delta['high']:,.2f}",
            ]
    assert published["B2"][2:] == ["0.00", "0.00 to 0.00"]
    assert published["B2"][1] != published["B2"][3]
