"""Day 20 uses only synthetic inputs here. The real Prediction file stays private."""

import json
from datetime import datetime, timedelta
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest

from fraud_detection import day20
from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.delay_report import conclusion, plot, summary
from fraud_detection.delayed_labels import DAY, WEEK, snapshot

ORIGIN = datetime(2000, 1, 1)
DELAY = 30 * DAY


def at(seconds):
    return ORIGIN + timedelta(seconds=seconds)


def frame(times, scores, labels):
    return pl.DataFrame({"TransactionDT": times, "lightgbm": scores, "isFraud": labels})


@pytest.fixture
def config():
    cfg = load_config()
    cfg["bootstrap"]["resamples"] = 100
    return cfg


def run(data, cfg, second=None):
    return snapshot(
        data["TransactionDT"].to_numpy(),
        data.head,
        cfg,
        at(second) if second is not None else None,
    )


def test_clock_excludes_future_events_and_does_not_fetch_pending_labels(config, tmp_path):
    reader = Mock(side_effect=AssertionError("No labels due"))
    seconds = np.array([10, 11, DELAY + 1])
    before = snapshot(seconds, reader, config, at(9))
    assert before["seen"] == before["pending"] == 0
    assert before["days"] == []
    result = snapshot(seconds, reader, config, at(DELAY))
    reader.assert_not_called()
    assert (result["seen"], result["eligible"], result["pending"]) == (2, 0, 2)
    assert result["overall"] is None
    assert result["weeks"][0]["metrics"] is None
    assert "Chưa đủ" in summary(result)
    plot(result, tmp_path / "waiting.png")
    assert (tmp_path / "waiting.png").stat().st_size > 0


def test_exact_delay_inclusive_with_ties_and_pending_outcomes_hidden(config):
    times = [10, 10, 11, 12]
    valid = frame(times, [0.0, 1.0, 0.6, 0.8], [0, 1, 0, 1])
    changed = frame(times, [0.0, 1.0, 2.0, -1.0], [0, 1, 99, 99])
    assert run(valid, config, DELAY + 9)["eligible"] == 0
    now = run(valid, config, DELAY + 10)
    assert now == run(changed, config, DELAY + 10)
    assert (now["eligible"], now["pending"]) == (2, 2)
    assert now["overall"]["frauds"] == 1
    assert now["overall"]["ece10"] == now["overall"]["brier"] == 0
    assert run(valid, config, DELAY + 11)["eligible"] == 3
    with pytest.raises(ValueError, match="binary"):
        run(changed, config, DELAY + 11)


def test_partial_week_and_single_class_do_not_create_false_rankings(config):
    data = frame([0, WEEK - 1, WEEK, WEEK], [0.1, 0.3, 0.6, 0.8], [0, 0, 0, 1])
    result = run(data, config)
    first, final = result["weeks"]
    assert first["end_exclusive"] == final["start"] == at(WEEK).isoformat()
    assert first["available_at"] == at(WEEK - 1 + DELAY).isoformat()
    assert first["eligible"] == final["eligible"] == 2
    assert not first["partial"] and final["partial"]
    assert first["metrics"]["ece10"] == pytest.approx(0.2)
    assert first["metrics"]["brier"] == pytest.approx(0.05)
    assert first["metrics"]["pr_auc"] is None
    assert first["metrics"]["recall_at_fpr"] is None
    assert final["metrics"]["pr_auc"] == pytest.approx(1)
    assert result["vs_week_1"] == []
    json.dumps(result, allow_nan=False)


def test_pooled_ece_recomputes_bins_instead_of_averaging_days(config):
    data = frame([1, DAY + 1, DAY + 2, DAY + 3], [0.25] * 4, [1, 0, 0, 0])
    result = run(data, config)
    assert [d["metrics"]["ece10"] for d in result["days"]] == [0.75, 0.25]
    assert result["overall"]["ece10"] == 0
    assert result["overall"]["brier"] == pytest.approx(0.1875)
    assert result["overall"]["bias"] == 0


@pytest.mark.parametrize("worse", [True, False])
def test_only_completed_full_weeks_support_a_signal(config, worse):
    times = np.array([d * DAY + t for d in range(14) for t in (0, DAY - 1)] + [2 * WEEK])
    scores = [0.0, 1.0] * 7 + ([0.4, 0.6] if worse else [0.0, 1.0]) * 7 + [0.8]
    data = frame(times, scores, [0, 1] * 14 + [1])
    assert run(data, config, 2 * WEEK + DELAY - 2)["vs_week_1"] == []
    report = run(data, config, 2 * WEEK + DELAY - 1)
    assert report["pending"] == 1
    assert report["weeks"][-1]["metrics"] is None
    (change,) = report["vs_week_1"]
    assert change["week"] == 2
    assert change["deterioration"] is worse
    expected = 0.4 if worse else 0.0
    assert change["ece10_interval"] == pytest.approx([expected, expected])
    assert all(v == pytest.approx(expected) for v in change["delta"].values())
    assert ("tuần 2" in conclusion(report)) is worse
    assert run(data, config)["vs_week_1"] == report["vs_week_1"]


def test_changed_delay_cannot_silently_relax_the_minimum(config):
    data = frame([1, 2], [0.2, 0.8], [0, 1])
    config["label_delay_days"] = 29
    with pytest.raises(ValueError, match="at least 30"):
        run(data, config)
    config["label_delay_days"] = 31
    assert run(data, config, DELAY + 2)["eligible"] == 0


def test_unordered_times_and_unexpected_labels_fail(config):
    with pytest.raises(ValueError, match="sorted"):
        run(frame([2, 1], [0.2, 0.5], [1, 0]), config)
    with pytest.raises(ValueError, match="prefix"):
        snapshot(np.array([0, 1]), lambda n: frame([1, 0], [0.1, 0.2], [0, 1]), config)
    with pytest.raises(ValueError, match="whole seconds"):
        run(frame([0], [0.2], [0]), config, DELAY + 0.5)


def test_source_integrity_and_projection_before_label_read(config, tmp_path, monkeypatch):
    pred = tmp_path / "calibration_predictions.parquet"
    lock = tmp_path / "locked_params.json"
    lock.write_text("{}", encoding="utf-8")
    frame([0, 1, 2], [0.1, 0.3, 0.2], [0, 1, 1]).write_parquet(pred)
    monkeypatch.setattr(day20, "PRED", sha256(pred))
    monkeypatch.setattr(day20, "LOCK", sha256(lock))
    reader = Mock(wraps=pl.read_parquet)
    monkeypatch.setattr(pl, "read_parquet", reader)
    result = day20.replay(tmp_path, config, at(DELAY))
    assert result["eligible"] == 1
    first, second = reader.call_args_list
    assert first.kwargs["columns"] == ["TransactionDT"]
    assert second.kwargs["n_rows"] == 1
    assert second.kwargs["columns"] == ["TransactionDT", "lightgbm", "isFraud"]
    lock.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="version 14"):
        day20.replay(tmp_path, config)
    assert reader.call_count == 2
