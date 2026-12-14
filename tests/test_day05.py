import json

import polars as pl
import pytest

from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.day05 import reproduce


def test_rebuild_reuse_and_verify_calibration_only(tmp_path):
    merged = tmp_path / "merged.parquet"
    n = 400
    pl.DataFrame(
        {
            "TransactionDT": [i * 3600 for i in range(n)],
            "TransactionID": list(range(n)),
            "TransactionAmt": [90, 200, 4, 5, 15] * (n // 5),
            "isFraud": [0, 1, 0, 1, 0] * (n // 5),
        }
    ).write_parquet(merged)
    config = load_config()
    config["merged_sha256"] = sha256(merged)
    config["bootstrap"]["resamples"] = 20
    config["baseline"]["n_jobs"] = 1
    out = tmp_path / "run"
    full = reproduce(config, tmp_path, tmp_path, out)
    assert full["evaluation_split"] == full["policy"]["selected_on"] == "calibration"
    assert full["rows"] == 40
    assert full["bootstrap"]["first_second"] == 280 * 3600
    assert full["bootstrap"]["last_second"] == 319 * 3600
    assert full["savings"] >= 0
    b1, b2 = full["metrics"]["B1"], full["metrics"]["B2"]
    for name in ("pr_auc", "average_precision", "brier", "recall_at_fpr"):
        assert b1[name] == b2[name]
    assert full["policy"]["threshold"] == b2["threshold"]
    assert full["policy"]["operator"] == ">="
    assert full == reproduce(config, tmp_path, tmp_path, out, verify_only=True)
    base = out / "day-04"
    assert full == reproduce(config, tmp_path, tmp_path, tmp_path / "cached", base)
    with pytest.raises(ValueError, match="separate"):
        reproduce(config, tmp_path, tmp_path, base, base)

    policy = out / "policy.json"
    policy.write_text(json.dumps(full["policy"] | {"threshold": -1}), encoding="utf-8")
    with pytest.raises(ValueError, match="Saved policy"):
        reproduce(config, tmp_path, tmp_path, out, verify_only=True)
    source = base / "metrics.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    source.write_text(json.dumps(data | {"evaluation_split": "test"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Calibration results only"):
        reproduce(config, tmp_path, tmp_path, tmp_path / "invalid", base)
    assert not (tmp_path / "invalid").exists()
