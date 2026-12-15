"""Read and validate the shared experiment configuration."""

import math
import os
import re
from datetime import datetime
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


def validate_step_up(section: dict) -> None:
    _check_numbers(section, {"c_su", "r", "a"}, "step_up")
    if section["r"] > 1 or section["a"] > 1:
        raise ValueError("step_up.r and step_up.a must be probabilities in [0, 1]")


def load_config(path: Path | str = "config.yaml") -> dict:
    """Fail before reading data if the experiment settings are invalid."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping")
    for key in ("seed", "label_delay_days"):
        if type(config.get(key)) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer")

    if type(config.get("min_frauds_per_split")) is not int or config["min_frauds_per_split"] < 1:
        raise ValueError("min_frauds_per_split must be a positive integer")
    try:
        origin = datetime.fromisoformat(config.get("simulated_origin"))
    except (TypeError, ValueError) as exc:
        raise ValueError("simulated_origin must be an ISO date/time string") from exc
    if origin.tzinfo is not None:
        raise ValueError("simulated_origin must not specify a time zone")
    digest = config.get("merged_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("merged_sha256 must be a lowercase SHA-256 digest")

    baseline = config.get("baseline")
    _check_numbers(baseline, {"threshold", "max_fpr", "n_jobs"}, "baseline")
    if baseline["threshold"] > 1 or baseline["max_fpr"] > 1:
        raise ValueError("baseline threshold and max_fpr must be in [0, 1]")
    if type(baseline["n_jobs"]) is not int or baseline["n_jobs"] < 1:
        raise ValueError("baseline.n_jobs must be a positive integer")

    bootstrap = config.get("bootstrap")
    _check_numbers(bootstrap, {"block_seconds", "resamples", "confidence"}, "bootstrap")
    for key, minimum in (("block_seconds", 1), ("resamples", 2)):
        if type(bootstrap[key]) is not int or bootstrap[key] < minimum:
            raise ValueError(f"bootstrap.{key} must be an integer >= {minimum}")
    if not 0 < bootstrap["confidence"] < 1:
        raise ValueError("bootstrap.confidence must be in (0, 1)")

    _check_numbers(config.get("split"), SPLITS, "split")
    ratios = config["split"].values()
    if min(ratios) <= 0 or not math.isclose(sum(ratios), 1.0):
        raise ValueError("split ratios must be positive and sum to 1")
    _check_numbers(config.get("cost_matrix"), COSTS, "cost_matrix")
    # Archived configurations from the two-action experiments predate STEP_UP.
    if "step_up" in config:
        validate_step_up(config["step_up"])
    device = os.environ.get("FRAUD_TRAIN_DEVICE", "cpu")
    if device not in {"cpu", "gpu"}:
        raise ValueError("FRAUD_TRAIN_DEVICE must be cpu or gpu")
    if device == "gpu":
        config["train_device"] = device
    return config
