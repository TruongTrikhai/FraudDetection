import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
import xgboost as xgb
import yaml
from polars.testing import assert_frame_equal

from fraud_detection.baselines import fit_encoder, fit_predict, read_development, transform
from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.day04 import reproduce
from fraud_detection.split import temporal_split


@pytest.fixture
def sample():
    return pl.DataFrame(
        {
            "TransactionID": list(range(3000, 3200)),
            "TransactionDT": list(range(200)),
            "isFraud": [0, 0, 0, 1] * 50,
            "TransactionAmt": [10.0, 12.0, 3.5, 50.0] * 50,
            "ProductCD": ["W", "C", None, "W"] * 35 + ["NEW"] * 20 + ["TEST"] * 40,
            "D1": [None, 1, 2, 3] * 50,
        }
    ).with_columns(pl.col("ProductCD").cast(pl.Categorical))


def test_encoder_uses_training_values_only(sample):
    train = sample.head(140).with_columns(uid=pl.lit("x"), split=pl.lit("train"), simulated_at=1)
    encoder = fit_encoder(train)
    assert encoder["columns"] == ["TransactionDT", "TransactionAmt", "ProductCD", "D1"]
    assert encoder["categories"] == {"ProductCD": ["C", "W"]}
    assert transform(train, encoder).dtype == np.float32
    assert transform(train, encoder)[0, 2] == 1
    assert np.isnan(transform(sample.slice(140, 20), encoder)[:, 2]).all()
    assert np.isnan(transform(train, encoder)[2, 2])


def test_test_values_cannot_affect_training_or_calibration(sample, tmp_path):
    path = tmp_path / "rows.parquet"
    index = temporal_split(sample, load_config())
    sample.write_parquet(path)
    before = read_development(path, index)
    sample.with_columns(
        pl.when(pl.col("TransactionDT") >= 160).then(9).otherwise("isFraud").alias("isFraud"),
        pl.when(pl.col("TransactionDT") >= 160)
        .then(1e8)
        .otherwise("TransactionAmt")
        .alias("TransactionAmt"),
    ).reverse().write_parquet(path)
    after = read_development(path, index)
    for part, original in zip(after, before, strict=True):
        assert_frame_equal(part, original, check_dtypes=False)
    assert [len(part) for part in after] == [140, 20]
    with pytest.raises(ValueError, match="strictly precede"):
        fit_predict(after[1], after[0], load_config(), tmp_path)


def test_end_to_end_and_reload_both_models(sample, tmp_path):
    merged = tmp_path / "merged.parquet"
    sample.reverse().write_parquet(merged)
    config = load_config()
    config["merged_sha256"] = sha256(merged)
    config["baseline"]["n_jobs"] = 1
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config), encoding="utf8")
    out = tmp_path / "artifacts"
    result = reproduce(config, tmp_path, tmp_path, out)
    assert result["evaluation_split"] == "calibration"
    assert result["calibration_rows"] == 20
    assert result["train_rows"] == 140
    assert all(m["threshold"] == 0.5 for m in result["metrics"].values())
    predictions = pl.read_parquet(out / "calibration_predictions.parquet")
    assert predictions["TransactionID"].to_list() == list(range(3140, 3160))
    encoder = json.loads((out / "features.json").read_text(encoding="utf8"))
    x_cal = transform(sample.slice(140, 20), encoder)
    b0 = xgb.XGBClassifier(n_jobs=1)
    b0.load_model(out / "B0.ubj")
    b1 = lgb.Booster(model_file=str(out / "B1.txt"))
    np.testing.assert_allclose(b0.predict_proba(x_cal)[:, 1], predictions["B0"])
    np.testing.assert_allclose(b1.predict(x_cal, num_threads=1), predictions["B1"])

    command = [
        sys.executable,
        "-X",
        "utf8",
        str(Path(__file__).resolve().parents[1] / "src/evaluate.py"),
        "--data-dir",
        str(tmp_path),
        "--report-dir",
        str(out),
        "--config",
        str(config_file),
    ]
    subprocess.run(command, check=True, capture_output=True)
    predictions.reverse().write_parquet(out / "calibration_predictions.parquet")
    check = subprocess.run(command, capture_output=True)
    assert check.returncode != 0
    assert b"hash mismatch" in check.stderr

    # A replacement file can have a matching digest but bogus labels.
    pred_path = out / "calibration_predictions.parquet"
    predictions.with_columns((1 - pl.col("isFraud")).alias("isFraud")).write_parquet(pred_path)
    result["predictions_sha256"] = sha256(pred_path)
    (out / "metrics.json").write_text(json.dumps(result), encoding="utf8")
    check = subprocess.run(command, capture_output=True)
    assert check.returncode != 0
    assert b"amounts or labels differ" in check.stderr
