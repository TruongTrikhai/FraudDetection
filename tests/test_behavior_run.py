import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import yaml

from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.split import KEYS


def test_report_with_no_labels_and_read_only_checks(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    source = data / "merged.parquet"
    frame = pl.DataFrame(
        {
            "TransactionID": list(range(20)),
            "TransactionDT": list(range(20)),
            "TransactionAmt": [5.25] * 20,
            "card1": [12] * 20,
            "D1": [0] * 20,
            "addr1": [30] * 20,
            "DeviceInfo": [None] * 20,
            "ProductCD": ["W"] * 20,
        }
    )
    frame.reverse().write_parquet(source)
    config = load_config()
    config["merged_sha256"] = sha256(source)
    settings = tmp_path / "settings.yaml"
    settings.write_text(yaml.safe_dump(config), encoding="utf-8")
    report = tmp_path / "reports"
    cmd = [
        sys.executable,
        "-I",
        "-X",
        "utf8",
        str(Path(__file__).resolve().parents[1] / "src/features_offline.py"),
        "--config",
        str(settings),
        "--data-dir",
        str(data),
        "--report-dir",
        str(report),
        "--behavior",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    table = data / "features.parquet"
    features = pl.read_parquet(table)
    assert features.select(KEYS).equals(frame.select(KEYS))
    assert features.shape == (20, 60)
    info = json.loads((report / "features.json").read_text(encoding="utf8"))
    assert info["features_sha256"] == sha256(table)
    assert set(info["coverage"]) == {"train", "calibration"}
    assert info["coverage"]["train"]["uid_new"] == 1
    assert info["coverage"]["calibration"]["uid_seen"] == 2
    assert info["coverage"]["calibration"]["ratios"]["uid_amt_over_mean_30d"] == 2
    assert features["product_txn_count_all"].to_list() == list(range(20))
    assert (report / "README.md").is_file()
    verify = [*cmd, "--verify-only"]
    subprocess.run(verify, check=True, capture_output=True)

    # Tampering with both checksums cannot disguise a change to a reference value.
    features.with_columns(product_mean_amt_all=pl.lit(23.0)).write_parquet(table)
    digest = sha256(table)
    table.with_suffix(".parquet.sha256").write_text(
        f"{digest}  features.parquet\n", encoding="utf8"
    )
    info["features_sha256"] = digest
    (report / "features.json").write_text(json.dumps(info), encoding="utf8")
    check = subprocess.run(verify, capture_output=True)
    assert check.returncode and b"Saved features differ" in check.stderr
    assert sha256(table) == digest
    features.select(*KEYS, *info["groups"]["velocity"]).reverse().write_parquet(
        data / "velocity.parquet"
    )
    check = subprocess.run(cmd, capture_output=True)
    assert check.returncode and b"Velocity features differ" in check.stderr
    assert sha256(table) == digest
