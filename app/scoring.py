"""Load the verified Kaggle M4 inputs once and score a single raw transaction."""

import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter_ns

import numpy as np

from app.decision_engine import decide_three, expected_costs
from app.explainer import explain
from app.schemas import MODEL_FIELDS, Decision, History
from fraud_detection.calibration import apply_calibrator
from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.ingest import TEXT_FIELDS

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports/day-13/metrics.json"


def artifact_dir() -> Path:
    return Path(os.getenv("FRAUD_ARTIFACT_DIR", ROOT / "artifacts/kaggle/output-v21"))


class Scorer:
    def __init__(self, model, encoder: dict, calibrator: dict, config: dict):
        if (
            encoder["columns"] != list(MODEL_FIELDS)
            or set(encoder["categories"]) != TEXT_FIELDS
            or model.num_feature() != len(MODEL_FIELDS)
        ):
            raise ValueError("Model, encoder and raw request fields must match")
        self.model = model
        self.categories = {
            name: {value: i for i, value in enumerate(values)}
            for name, values in encoder["categories"].items()
        }
        self.calibrator = calibrator
        self.cost_matrix = config["cost_matrix"]
        self.step_up = config["step_up"]
        self._lock = Lock()

    def encode(self, raw: dict) -> np.ndarray:
        """Single-row equivalent of baselines.transform with cached category maps."""
        values = [
            self.categories[name].get(raw.get(name)) if name in self.categories else raw.get(name)
            for name in MODEL_FIELDS
        ]
        # Missing values and unseen text become NaN. Category code zero remains valid.
        return np.asarray([values], dtype=np.float32)

    def score(self, raw: dict, history: dict, *, timings: dict | None = None) -> Decision:
        # The selected model only uses the raw columns. Keep history separate from X.
        started = perf_counter_ns()
        matrix = self.encode(raw)
        waiting = perf_counter_ns()
        with self._lock:
            acquired = perf_counter_ns()
            probability = float(self.model.predict(matrix, num_threads=1)[0])
            explaining = perf_counter_ns()
            explanation = explain(self.model, matrix, probability)
            explained = perf_counter_ns()
        calibrated = float(apply_calibrator(self.calibrator, probability))
        inputs = calibrated, raw["TransactionAmt"], self.cost_matrix, self.step_up
        decision = Decision(
            TransactionID=raw["TransactionID"],
            raw_probability=probability,
            fraud_probability=calibrated,
            action=decide_three(*inputs),
            expected_costs_usd=expected_costs(*inputs),
            history=History(**{key: history[key] for key in History.model_fields}),
            explanation=explanation,
        )
        if timings is not None:
            finished = perf_counter_ns()
            timings["model_wait_ms"] = (acquired - waiting) / 1e6
            timings["reasons_ms"] = (explained - explaining) / 1e6
            timings["scoring_ms"] = (
                (waiting - started) + (explaining - acquired) + (finished - explained)
            ) / 1e6
        return decision


def load_scorer(directory: Path) -> Scorer:
    """Trust the published Day 13 checksums, never a manifest beside the candidate files."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    hashes = manifest["sha256"]
    for name in ("lightgbm.txt", "encoder.json", "calibrator.json", "config.yaml"):
        expected = manifest["config_sha256"] if name == "config.yaml" else hashes[name]
        if sha256(directory / name) != expected:
            raise ValueError(f"Day 13 checksum mismatch for {name}")

    encoder = json.loads((directory / "encoder.json").read_text(encoding="utf-8"))
    platt = json.loads((directory / "calibrator.json").read_text(encoding="utf-8"))
    if (
        platt["source"]["model_sha256"] != hashes["lightgbm.txt"]
        or platt["calibrator"]["method"] != "platt"
    ):
        raise ValueError("Calibrator is not the frozen Platt model for this classifier")
    import lightgbm as lgb

    model = lgb.Booster(model_file=str(directory / "lightgbm.txt"))
    return Scorer(model, encoder, platt["calibrator"], load_config(directory / "config.yaml"))
