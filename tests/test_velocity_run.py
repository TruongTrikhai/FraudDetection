import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import yaml

from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.ingest import build_parquet
from fraud_detection.split import KEYS


def test_velocity_from_csv_and_read_only_verification(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    data = tmp_path / "data"
    report = tmp_path / "report"
    tx = pl.DataFrame(
        {
            "TransactionID": list(range(1, 21)),
            "TransactionDT": list(range(20)),
            "TransactionAmt": [5.25] * 20,
            "isFraud": [0, 1] * 10,
            "card1": [12] * 20,
            "addr1": [30] * 20,
            "D1": [0] * 20,
        }
    )
    tx.reverse().write_csv(raw / "train_transaction.csv")
    pl.DataFrame({"TransactionID": [1, 15, 17], "DeviceInfo": ["D"] * 3}).write_csv(
        raw / "train_identity.csv"
    )
    config = load_config()
    config["merged_sha256"] = build_parquet(raw, tmp_path / "reference.parquet")
    settings = tmp_path / "config.yaml"
    settings.write_text(yaml.safe_dump(config), encoding="utf-8")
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
        "--input-dir",
        str(raw),
        "--report-dir",
        str(report),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    path = data / "velocity.parquet"
    out = pl.read_parquet(path)
    assert out.shape == (20, 20)
    assert out.select(KEYS).equals(tx.select(KEYS))
    assert not set(out.columns) & {"isFraud", "uid", "DeviceInfo", "split", "TransactionAmt"}
    assert out["uid_txn_count_1h"].to_list() == list(range(20))
    assert out["uid_amt_sum_7d"][-1] == 19 * 5.25
    assert out["device_txn_count_1h"][14] == 1
    assert out["device_txn_count_1h"][16] == 2
    summary = json.loads((report / "velocity.json").read_text(encoding="utf-8"))
    assert summary["velocity_sha256"] == sha256(path)
    assert set(summary["coverage"]) == {"train", "calibration"}
    assert summary["coverage"]["calibration"]["uid"]["ever_seen"] == 2
    assert (report / "README.md").is_file()
    subprocess.run([*cmd, "--verify-only"], check=True, capture_output=True)
    out.reverse().write_parquet(path)
    digest = sha256(path)
    check = subprocess.run([*cmd, "--verify-only"], capture_output=True)
    assert check.returncode and b"Velocity SHA-256 mismatch" in check.stderr
    assert sha256(path) == digest
    bad_index = data / "uid_index.parquet"
    pl.read_parquet(bad_index).reverse().write_parquet(bad_index)
    check = subprocess.run(cmd, capture_output=True)
    assert check.returncode and b"Saved UID index differs" in check.stderr
    assert sha256(path) == digest
