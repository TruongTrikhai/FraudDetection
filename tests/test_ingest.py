import hashlib
import os
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fraud_detection.ingest import build_parquet, merge_training_data

ROOT = Path(__file__).resolve().parents[1]
TX = "train_transaction.csv"
IDENTITY = "train_identity.csv"


@pytest.fixture
def raw(tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    (folder / TX).write_text(
        "TransactionID,TransactionDT,isFraud,TransactionAmt,ProductCD,card1,M1,D1,V1\n"
        "30000003,30000001,0,25.5,W,110,T,,\n"
        "30000001,30000000,1,2.25,H,111,,2,\n"
        "30000002,30000000,0,9.75,W,112,F,3,0.5\n",
        encoding="utf-8",
    )
    (folder / IDENTITY).write_text(
        "TransactionID,id_01,id_33,DeviceInfo\n"
        '30000002,-1,1080x720,"Device, model"\n'
        "30000003,,1920x1080,Phone\n"
        "30000004,-2,,Other\n",
        encoding="utf-8",
    )
    return folder


def test_left_join_preserves_order_exact_keys_and_sparse_columns(raw):
    merged = merge_training_data(raw)
    assert merged["TransactionID"].to_list() == [30000003, 30000001, 30000002]
    assert merged["TransactionDT"].to_list() == [30000001, 30000000, 30000000]
    assert merged["isFraud"].to_list() == [0, 1, 0]
    assert merged["DeviceInfo"].to_list() == ["Phone", None, "Device, model"]
    assert merged["V1"].to_list() == [None, None, 0.5]
    assert merged.schema["TransactionID"] == pl.Int64
    assert merged.schema["TransactionDT"] == pl.Int64
    assert merged.schema["isFraud"] == pl.UInt8
    for field in ("TransactionAmt", "D1", "id_01", "V1"):
        assert merged.schema[field] == pl.Float32
    for field in ("DeviceInfo", "id_33", "ProductCD", "M1"):
        assert merged.schema[field].base_type() == pl.Categorical


@pytest.mark.parametrize("filename", [TX, IDENTITY])
@pytest.mark.parametrize("replacement", ["", "30000002"])
def test_bad_keys_are_rejected(raw, filename, replacement):
    path = raw / filename
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("30000003,", f"{replacement},"), encoding="utf-8")
    with pytest.raises(ValueError, match="TransactionID"):
        merge_training_data(raw)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("isFraud", "target", "missing columns"),
        (",0,25.5,", ",2,25.5,", "isFraud"),
        (",0,25.5,", ",,25.5,", "non-null"),
        ("25.5", "-1", "TransactionAmt"),
        ("25.5", "inf", "TransactionAmt"),
    ],
)
def test_invalid_transactions_are_rejected(raw, old, new, message):
    path = raw / TX
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        merge_training_data(raw)


def test_hash_guard_does_not_replace_previous_output(raw, tmp_path):
    output = tmp_path / "interim" / "merged.parquet"
    digest = build_parquet(raw, output)
    assert digest == hashlib.sha256(output.read_bytes()).hexdigest()
    assert_frame_equal(pl.read_parquet(output), merge_training_data(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_parquet(raw, output, expected_sha256="0" * 64)
    assert hashlib.sha256(output.read_bytes()).hexdigest() == digest


def test_cli_reproduces_parquet_across_processes(raw, tmp_path):
    output = tmp_path / "merged.parquet"
    command = [
        sys.executable,
        "-m",
        "fraud_detection.ingest",
        "--input-dir",
        str(raw),
        "--config",
        str(ROOT / "config.yaml"),
        "--output",
        str(output),
    ]
    # No data from competition test files is needed, even if they are present.
    (raw / "test_transaction.csv").write_text("invalid", encoding="utf-8")
    subprocess.run(command, check=True, env={**os.environ, "POLARS_MAX_THREADS": "1"})
    first = output.read_bytes()
    digest = hashlib.sha256(first).hexdigest()
    subprocess.run([*command, "--expected-sha256", digest], check=True)
    assert first == output.read_bytes()
