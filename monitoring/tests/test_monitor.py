"""Small, label-free controls with known distributions and split boundaries."""

import json
import math
from datetime import datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest

from fraud_detection.day02 import sha256
from fraud_detection.drift_report import write_reports
from monitor import (
    WEEK,
    categorical_bins,
    exceeds_limit,
    monitor,
    numeric_bins,
    read_inputs,
    weekly_windows,
)

ORIGIN = datetime(2000, 1, 1)


def sample(**columns):
    return pl.DataFrame({"TransactionDT": [0, 1, 2, 3, 4, 5, 6, 7], **columns})


def test_half_open_week_includes_last_second_and_never_splits_ties():
    times = np.array([5, WEEK + 4, WEEK + 5, WEEK + 5, 2 * WEEK + 5])
    weeks = weekly_windows(times, ORIGIN)
    assert [w["rows"] for w in weeks] == [2, 2, 1]
    assert [w["partial"] for w in weeks] == [False, False, True]
    assert weeks[0]["end_exclusive"] == weeks[1]["start"] == "2000-01-08T00:00:05"
    assert weeks[-1]["end_exclusive"] == "2000-01-15T00:00:06"
    assert not weekly_windows(np.array([0, WEEK - 1]), ORIGIN)[0]["partial"]


@pytest.mark.parametrize("times", [[], [2, 1], [0, WEEK * 2]])
def test_missing_or_out_of_order_windows_fail_loudly(times):
    with pytest.raises(ValueError):
        weekly_windows(np.array(times), ORIGIN)


def test_threshold_is_strict_before_display_rounding():
    assert not exceeds_limit(0.2)
    assert not exceeds_limit(0.19999999)
    assert exceeds_limit(0.20000001)


def test_categorical_codes_distinguish_rare_unseen_and_missing():
    values = pd.Series(["common"] * 2000 + ["rare", "new", None, "rare"])
    codes = categorical_bins(values, 2001)
    assert len(set(codes)) == 4
    assert codes[2000] == codes[-1]
    assert np.array_equal(codes[:2002], categorical_bins(values.iloc[:2002], 2001))


def test_numeric_bins_handle_constants_missing_and_new_extremes():
    values = np.array([5.0, 5.0, 5.0, 4.0, 6.0, np.nan])
    codes = numeric_bins(values, 3)
    assert len(set(codes)) == 4
    assert np.array_equal(codes[:4], numeric_bins(values[:4], 3))
    with pytest.raises(ValueError, match="Infinite"):
        numeric_bins(np.array([1.0, np.inf]), 1)


def test_identical_samples_with_missing_values():
    frame = sample(amount=[1, None, 3, 4] * 2, DeviceType=["a", "b", "a", None] * 2)
    report = monitor(frame, 4, ORIGIN)
    assert report["weeks"][0]["alerts"] == 0
    for feature in report["features"]:
        week = feature["weeks"][0]
        assert week["psi"] == 0
        assert feature["train_missing"] == week["missing"] == 0.25
    assert report["features"][0]["weeks"][0]["wasserstein"] == 0
    assert report["features"][1]["weeks"][0]["wasserstein"] is None


def test_psi_and_wasserstein_match_hand_calculations():
    frame = sample(amount=[0, 0, 4, 4, 3, 3, 7, 7], card1=[1, 1, 2, 2, 1, 1, 1, 2])
    report = monitor(frame, 4, ORIGIN)
    amount, card = (f["weeks"][0] for f in report["features"])
    assert amount["wasserstein"] == pytest.approx(3)
    assert amount["normalized"] == pytest.approx(1.5)
    assert card["psi"] == pytest.approx(0.25 * math.log(3))
    assert card["wasserstein"] is None
    assert card["unseen"] == 0
    assert amount["unseen"] is None
    assert card["alert"] and amount["alert"]
    assert report["weeks"][0]["alerts"] == 2


def test_missing_only_has_psi_and_no_invalid_distance():
    frame = sample(x=[None] * 4 + [1] * 4, y=[0.1] * 4 + [None] * 4, z=[None] * 8)
    features = monitor(frame, 4, ORIGIN)["features"]
    assert [f["weeks"][0]["alert"] for f in features] == [True, True, False]
    assert all(f["weeks"][0]["normalized"] is None for f in features)
    json.dumps(features, allow_nan=False)


def test_future_values_do_not_change_prior_week_or_reference():
    def run(future):
        frame = pl.DataFrame(
            {
                "TransactionDT": [0, 1, 2, 3, WEEK + 2, WEEK + 3],
                "x": [0, 1, 1, 1, *future],
                "isFraud": [1] * 6,
                "TransactionID": range(6),
            }
        )
        return monitor(frame, 2, ORIGIN)

    original, changed = run([0, 1]), run([999, 999])
    assert [f["name"] for f in original["features"]] == ["x"]
    first, second = original["features"][0]["weeks"]
    assert changed["features"][0]["weeks"][0] == first
    assert second["psi"] == second["wasserstein"] == 0
    assert changed["features"][0]["weeks"][1]["alert"]


def test_overlapping_slices_are_rejected():
    with pytest.raises(ValueError, match="overlap"):
        monitor(pl.DataFrame({"TransactionDT": [1, 2, 2], "x": [1, 2, 3]}), 2, ORIGIN)


def test_only_verified_non_test_rows_and_no_labels_are_projected(tmp_path, monkeypatch):
    path = tmp_path / "merged.parquet"
    data = pl.DataFrame(
        {
            "TransactionDT": range(10),
            "TransactionID": range(10),
            "isFraud": [1] * 10,
            "amount": [1] * 8 + [999, 999],
        }
    )
    data.write_parquet(path)
    config = {
        "split": {"train": 0.5, "calibration": 0.3, "test": 0.2},
        "merged_sha256": sha256(path),
        "simulated_origin": ORIGIN.isoformat(),
    }
    read = pl.read_parquet

    def guard(source, **options):
        if source == path:
            assert "isFraud" not in options["columns"]
            if "amount" in options["columns"]:
                assert options["n_rows"] == 8
        return read(source, **options)

    monkeypatch.setattr(pl, "read_parquet", guard)
    frame, n_train = read_inputs(config, tmp_path, tmp_path)
    assert (frame.height, n_train, frame["amount"].max()) == (8, 5, 1)
    assert set(frame.columns) == {"TransactionDT", "amount"}
    data.reverse().write_parquet(path)
    with pytest.raises(ValueError, match="SHA-256"):
        read_inputs(config, tmp_path, tmp_path)
    config["merged_sha256"] = sha256(path)
    with pytest.raises(ValueError, match="prefix"):
        read_inputs(config, tmp_path, tmp_path)


def test_reports_match_aggregates_and_exclude_raw_levels(tmp_path):
    frame = sample(DeviceType=["secret-value"] * 4 + [None, "new", "new", "secret-value"])
    frame = frame.rename({"DeviceType": "</script><script>alert(1)</script>"})
    report = monitor(frame, 4, ORIGIN)
    result = report["features"][0]["weeks"][0]
    assert result["missing"] == 0.25
    assert result["unseen"] == 0.5
    write_reports(report, tmp_path)
    html = (tmp_path / "drift.html").read_text(encoding="utf-8")
    payload = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(payload) == json.loads((tmp_path / "drift.json").read_bytes()) == report
    assert "secret-value" not in html
    assert "<script>alert(" not in html
    assert "drift.html" in (tmp_path / "README.md").read_text(encoding="utf-8")
