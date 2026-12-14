from pathlib import Path

import pytest
import yaml

from fraud_detection.config import load_config

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_experiment_assumptions():
    config = load_config(CONFIG)
    assert config["split"] == {"train": 0.7, "calibration": 0.1, "test": 0.2}
    assert config["label_delay_days"] == 30
    assert config["cost_matrix"] == {
        "true_positive": 0,
        "true_negative": 0,
        "false_negative_amount_rate": 1,
        "false_positive_base": 5,
        "false_positive_amount_rate": 0.15,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", True),
        ("label_delay_days", -1),
        ("min_frauds_per_split", 0),
        ("min_frauds_per_split", True),
        ("simulated_origin", "not-a-date"),
        ("simulated_origin", "2000-01-01T00:00:00Z"),
        ("merged_sha256", "wrong-hash"),
        ("baseline", {"threshold": 0.5, "max_fpr": 1.1, "n_jobs": 1}),
        ("baseline", {"threshold": 0.5, "max_fpr": 0.01, "n_jobs": 0}),
        ("bootstrap", {"block_seconds": 0, "resamples": 10, "confidence": 0.95}),
        ("bootstrap", {"block_seconds": 3600, "resamples": 1, "confidence": 0.95}),
        ("bootstrap", {"block_seconds": 3600, "resamples": 3, "confidence": 1}),
        ("split", {"train": 0.7, "calibration": 0.1, "test": 0.3}),
        ("split", {"train": 0.8, "calibration": 0, "test": 0.2}),
        ("cost_matrix", {}),
    ],
)
def test_invalid_configuration_is_rejected(tmp_path, field, value):
    config = load_config(CONFIG)
    config[field] = value
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        load_config(path)


@pytest.mark.parametrize("cost", [-1, float("nan"), "5"])
def test_cost_must_be_finite_and_non_negative(tmp_path, cost):
    config = load_config(CONFIG)
    config["cost_matrix"]["false_positive_base"] = cost
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="false_positive_base"):
        load_config(path)
