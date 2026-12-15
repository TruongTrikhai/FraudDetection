"""Calibrate the immutable Day 9 GPU winner on Calibration alone."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from fraud_detection.baselines import PREDICTION_KEYS
from fraud_detection.bootstrap import paired_block_bootstrap
from fraud_detection.calibration import METHODS, compare
from fraud_detection.calibration_gpu import GPUCalibrator
from fraud_detection.calibration_report import plot_reliability, report
from fraud_detection.config import load_config
from fraud_detection.day02 import ensure_merged, ensure_split, sha256
from fraud_detection.split import KEYS

# Public commitments to the private, verified version 14 outputs, in chronological order.
SCORES = "401f9a8548716392dd9eda7098d538dee9e0540ff1ad5ed8e35f707275b0d644"
ROWS = "1824071648d62a79f248064bc1cb9717cc0138674b05eb62b27bc0630757ef3b"
LOCK = "37382ee71b9014a9b0cd3e42fc9dba26cf96dc3b8d81caefc974d8609d5409fb"
PRED = "6a4739a0aa58b59f50e54b3a303c78474ac288cc285050d25ee9fcc32c224a51"
MODEL = "95102aca9656f78d8f9f4aa213ba6345ee796e128f9c30208a968ac7f8727297"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data):
    path.write_text(
        json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def load_calibration(source, config, data_dir, input_dir):
    path = source / "calibration_predictions.parquet"
    if path.is_file():
        lock = source / "locked_params.json"
        if sha256(lock) != LOCK or sha256(path) != PRED or _read(lock)["winner"] != "lightgbm":
            raise ValueError("Expected the locked GPU predictions from version 14")
        data = pl.read_parquet(path, columns=[*PREDICTION_KEYS, "lightgbm"])
    else:
        # A private scores-only input works if Kaggle cannot mount a prior
        # version of the same notebook. Recover labels from the original competition.
        s = np.load(source / "lightgbm-v14.npy", allow_pickle=False)
        if s.ndim != 1 or s.size != 59054:
            raise ValueError("Unexpected score vector")
        merged = ensure_merged(config, data_dir, input_dir)
        index = ensure_split(config, pl.read_parquet(merged, columns=KEYS), data_dir)
        times = index.filter(pl.col("split") == "calibration")["TransactionDT"]
        data = (
            pl.scan_parquet(merged)
            .filter(pl.col("TransactionDT").is_between(times[0], times[-1]))
            .select(PREDICTION_KEYS)
            .sort(KEYS)
            .collect()
            .with_columns(pl.Series("lightgbm", s))
        )
    digest = hashlib.sha256()
    for key, dtype in zip(PREDICTION_KEYS, ("<i8", "<i8", "<f4", "u1"), strict=True):
        digest.update(data[key].to_numpy().astype(dtype).tobytes())
    scores = hashlib.sha256(data["lightgbm"].to_numpy().astype("<f8").tobytes()).hexdigest()
    if digest.hexdigest() != ROWS or scores != SCORES:
        raise ValueError("Wrong Calibration rows or LightGBM scores")
    return data


def _matches(value, saved):
    """Allow only floating point roundoff between Linux and Windows."""
    if isinstance(value, dict):
        return (
            isinstance(saved, dict)
            and value.keys() == saved.keys()
            and all(_matches(v, saved[k]) for k, v in value.items())
        )
    if isinstance(value, list):
        return (
            isinstance(saved, list)
            and len(value) == len(saved)
            and all(_matches(a, b) for a, b in zip(value, saved, strict=True))
        )
    if isinstance(value, float) and isinstance(saved, float):
        return math.isclose(value, saved, abs_tol=1e-12, rel_tol=0)
    return value == saved


def run(data, config, out, *, trainer=None):
    """Train on the GPU or verify from saved fold parameters without any refitting."""
    verify = trainer is None
    manifest = out / "metrics.json"
    predictions = out / "calibration_oof.parquet"
    final = out / "calibrator.json"
    image = out / "reliability.png"
    if verify:
        saved = _read(manifest)
        for path in (predictions, final, image):
            if sha256(path) != saved["sha256"][path.name]:
                raise ValueError(f"Hash mismatch for {path.name}")
        result, oof = compare(data, saved=saved)
    else:
        out.mkdir(parents=True, exist_ok=True)
        result, oof = compare(data, fit=trainer.fit)
    intervals = {}
    y = oof["isFraud"].to_numpy().astype(float)
    for name in METHODS[1:]:
        stats, _ = paired_block_bootstrap(
            oof["TransactionDT"],
            (oof["raw"].to_numpy() - y) ** 2,
            (oof[name].to_numpy() - y) ** 2,
            seed=config["seed"],
            **config["bootstrap"],
        )
        intervals[name] = {k: v / len(oof) for k, v in stats["intervals"]["savings"].items()}
    result.update(
        {
            "source": {
                "kaggle_version": 14,
                "winner": "lightgbm",
                "model_sha256": MODEL,
                "lock_sha256": LOCK,
                "scores_sha256": SCORES,
                "rows_sha256": ROWS,
            },
            "fit_device": saved["fit_device"] if verify else trainer.device,
            "calibration_rows": len(data),
            "evaluation_split": "calibration_forward",
            "bootstrap": {
                **config["bootstrap"],
                "seed": config["seed"],
                "blocks": stats["blocks"],
                "raw_minus_calibrated": intervals,
            },
        }
    )
    exported = {"source": result["source"], "fit_rows": len(data), "calibrator": result["final"]}
    if verify:
        if exported != _read(final):
            raise ValueError("Calibration replay mismatch")
        assert_frame_equal(oof, pl.read_parquet(predictions), abs_tol=1e-12, rel_tol=0)
    else:
        oof.write_parquet(predictions, compression="zstd")
        _write(final, exported)
        plot_reliability(result, image)
    result["sha256"] = {p.name: sha256(p) for p in (predictions, final, image)}
    if verify:
        if not _matches(result, saved):
            raise ValueError("Metrics or calibration split mismatch")
    else:
        _write(manifest, result)
        (out / "README.md").write_text(report(result), encoding="utf-8", newline="\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--day09-dir", type=Path, default=Path("artifacts/day-09-gpu"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-10"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    data = load_calibration(args.day09_dir, config, args.data_dir, args.input_dir)
    trainer = None
    if not args.verify_only:
        trainer = GPUCalibrator()
        print("Calibration GPU", trainer.device, flush=True)
    result = run(data, config, args.report_dir, trainer=trainer)
    print(report(result))


if __name__ == "__main__":
    main()
