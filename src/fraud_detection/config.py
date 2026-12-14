"""Read and validate the shared experiment configuration."""

import math
from pathlib import Path

import yaml

SPLITS = {"train", "calibration", "test"}
COSTS = {
    "true_positive",
    "true_negative",
    "false_negative_amount_rate",
    "false_positive_base",
    "false_positive_amount_rate",
}


def _check_numbers(section: object, keys: set[str], name: str) -> None:
    if not isinstance(section, dict) or section.keys() != keys:
        raise ValueError(f"{name} must contain {sorted(keys)}")
    for key, value in section.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name}.{key} must be a finite non-negative number")


def load_config(path: Path | str = "config.yaml") -> dict:
    """Fail before reading data if the experiment settings are invalid."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping")
    for key in ("seed", "label_delay_days"):
        if type(config.get(key)) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer")

    _check_numbers(config.get("split"), SPLITS, "split")
    ratios = config["split"].values()
    if min(ratios) <= 0 or not math.isclose(sum(ratios), 1.0):
        raise ValueError("split ratios must be positive and sum to 1")
    _check_numbers(config.get("cost_matrix"), COSTS, "cost_matrix")
    return config
