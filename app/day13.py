"""Final chronological evaluation. Default mode renders saved aggregates only."""

import argparse
import hashlib
import json
import shutil
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb

from app.decision_engine import decide, decide_three
from fraud_detection.baselines import EXCLUDED, fit_encoder, read_slice, transform
from fraud_detection.calibration import apply_calibrator, verify_fit
from fraud_detection.config import load_config
from fraud_detection.day02 import ensure_merged, ensure_split, sha256
from fraud_detection.day10 import MODEL
from fraud_detection.final_eval import SCORES, THRESHOLDS, measure
from fraud_detection.final_report import render
from fraud_detection.split import KEYS, validate_split

PUBLIC = Path("reports/day-13/metrics.json")
SIZES = {"train": 413378, "calibration": 59054, "test": 118108}
CONFIG = "d31995b17148db55efe708b94320f0750bd198bd4596e6fe7632ef3f6b6b63f5"
ENCODER = "035e63c31773ac2c5afe5d3cc67f8aafd6eaefbadfb2b1451bb154dbe79ad4fd"
FROZEN = {
    "B2.txt": "2267236c1b4fe58e6b899ec2eb23559ca6839ac47c273f630e9d9413defacc37",
    "lightgbm.txt": MODEL,
    "calibrator.json": "e563ca411c2e8e63b75358f7baf9cd3e0d83cb9d4cd1635a1df34aba76c78fba",
}
# V14 scores in chronological order, quantized only for cross-platform validation.
CALIBRATION = {
    "default": "9c9b6579db1273862b2314dc8d789b600c2117b64a3006ab51334690b3082d01",
    "tuned": "b4bd50f1294afe745d98408fe0537b4ea7093ccc757ee93dc968edaa32f77dc8",
}


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


def check_hashes(folder, hashes):
    for name, digest in hashes.items():
        if Path(name).name != name or sha256(folder / name) != digest:
            raise ValueError(f"Artifact mismatch: {name}")


def train_b0(train, encoder, config, path):
    """Day 4 default XGBoost recipe with mandatory CUDA and no CPU fallback."""
    if config.get("train_device") != "gpu" or not xgb.build_info().get("USE_CUDA"):
        raise RuntimeError("B0 requires the GPU configuration and a CUDA build")
    model = xgb.XGBClassifier(
        device="cuda:0",
        tree_method="hist",
        n_jobs=config["baseline"]["n_jobs"],
        random_state=config["seed"],
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="(?s).*(No visible GPU|setting device to CPU).*")
        model.fit(transform(train, encoder), train["isFraud"].to_numpy())
    used = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
    if not used.startswith("cuda"):
        raise RuntimeError("B0 failed to train on CUDA")
    print("B0 GPU", used, flush=True)
    model.save_model(path)
    return used


def predict(frame, models, encoder, platt, config):
    """One prediction per unique classifier. No target enters this function."""
    if "isFraud" in frame.columns or EXCLUDED.intersection(encoder["columns"]):
        raise ValueError("Label or identifier in model input")
    x = transform(frame, encoder)
    threads = config["baseline"]["n_jobs"]
    scores = {
        "xgboost": models["xgboost"].predict(xgb.DMatrix(x, nthread=threads)),
        "default": models["default"].predict(x, num_threads=threads),
        "tuned": models["tuned"].predict(x, num_threads=threads),
    }
    scores["platt"] = apply_calibrator(platt, scores["tuned"])
    for v in scores.values():
        if v.shape != (len(frame),) or not ((v >= 0) & (v <= 1)).all():
            raise ValueError("Invalid predictions")
    return decide_all(frame.select(*KEYS, "TransactionAmt"), scores, config)


def decide_all(keys, scores, config):
    if keys.columns != [*KEYS, "TransactionAmt"]:
        raise ValueError("Actions require only keys, amounts and model scores")
    cm = config["cost_matrix"]
    amount = keys["TransactionAmt"].to_numpy()
    actions = {
        k: np.where(scores[SCORES[k]] >= t, "BLOCK", "APPROVE") for k, t in THRESHOLDS.items()
    }
    actions["M3"] = decide(scores["platt"], amount, cm)
    actions["M4"] = decide_three(scores["platt"], amount, cm, config["step_up"])
    return keys.with_columns(pl.Series(k, v) for k, v in (scores | actions).items())


def prepare(merged, index, source, out, config, *, rehearsal_b0=None):
    """Verify all inputs and rehearse the complete evaluation on Calibration only."""
    check_hashes(source, FROZEN)
    for name in FROZEN:
        shutil.copyfile(source / name, out / name)
    train = read_slice(merged, index, "train")
    encoder = fit_encoder(train)
    write_json(out / "encoder.json", encoder)
    check_hashes(out, {"encoder.json": ENCODER})
    path = out / "B0.ubj"
    if rehearsal_b0 is None:
        device = train_b0(train, encoder, config, path)
    else:
        shutil.copyfile(rehearsal_b0, path)
        device = "rehearsal"
    del train

    booster = xgb.Booster()
    booster.load_model(path)
    booster.set_param({"nthread": config["baseline"]["n_jobs"]})
    models = {
        "xgboost": booster,
        "default": lgb.Booster(model_file=str(out / "B2.txt")),
        "tuned": lgb.Booster(model_file=str(out / "lightgbm.txt")),
    }
    calibration = read_slice(merged, index, "calibration")
    platt = json.loads((out / "calibrator.json").read_text(encoding="utf-8"))["calibrator"]
    inputs = (models, encoder, platt, config)
    decisions = predict(calibration.drop("isFraud"), *inputs)
    for name, digest in CALIBRATION.items():
        values = np.rint(decisions[name].to_numpy() * 1e9).astype("<i8")
        if hashlib.sha256(values.tobytes()).hexdigest() != digest:
            raise ValueError(f"Calibration drift in {name}")
    verify_fit(platt, decisions["tuned"], calibration["isFraud"])
    summary, table = measure(decisions, calibration.select(*KEYS, "isFraud"), config)
    for k, expected in (("B2", 181326.8070763886), ("M1", 182122.48412770627)):
        if abs(summary["policies"][k]["total"] - expected) > 1e-7:
            raise ValueError(f"Calibration mismatch in {k}")
    practice = out / "calibration"
    practice.mkdir(exist_ok=True)
    summary["evaluation_split"] = "calibration"
    write_json(practice / "metrics.json", summary)
    render(summary, practice)
    table.write_parquet(practice / "decisions.parquet", compression="zstd")
    print("Calibration checks passed", len(table), flush=True)
    return inputs, device


def claim(out):
    """Create a durable marker before reading the holdout. Never auto-retry."""
    if PUBLIC.exists() or (out / "metrics.json").exists():
        raise FileExistsError("Final results already exist. Use aggregate replay.")
    with (out / "test.started").open("x", encoding="utf-8") as f:
        f.write("Test opened once. Do not restart inference.\n")


def evaluate_once(merged, index, out, inputs, device):
    """Run after preflight. Persist decisions before the first label-based calculation."""
    config = inputs[-1]
    if not device.startswith("cuda"):
        raise ValueError("Rehearsal cannot open Test")
    validate_split(index, sum(SIZES.values()))
    expected = index.filter(pl.col("split") == "test").select(KEYS)
    if len(expected) != SIZES["test"]:
        raise ValueError("Unexpected holdout size")
    claim(out)
    print("Test opened once", flush=True)
    holdout = pl.scan_parquet(merged).filter(
        pl.col("TransactionDT") >= expected["TransactionDT"][0]
    )
    frame = holdout.drop("isFraud").sort(KEYS).collect()
    if not expected.equals(frame.select(KEYS)):
        raise ValueError("Holdout key mismatch")
    decisions = predict(frame, *inputs)
    decisions.write_parquet(out / "actions.parquet", compression="zstd")
    del frame
    truth = holdout.select(*KEYS, "isFraud").sort(KEYS).collect()
    summary, table = measure(decisions, truth, config)
    table.write_parquet(out / "decisions.parquet", compression="zstd")
    summary.update(
        {
            "evaluation_split": "test",
            "train_rows": SIZES["train"],
            "calibration_rows": SIZES["calibration"],
            "fit_device_b0": device,
            "step_up_simulated": True,
            "step_up": config["step_up"],
            "cost_matrix": config["cost_matrix"],
            "config_sha256": CONFIG,
            "seed": config["seed"],
            "sha256": {
                name: sha256(out / name)
                for name in (
                    *FROZEN,
                    "B0.ubj",
                    "encoder.json",
                    "actions.parquet",
                    "decisions.parquet",
                    "test.started",
                    "protocol.json",
                )
            },
        }
    )
    write_json(out / "metrics.json", summary)
    return summary


def experiment(args):
    out = args.report_dir
    config = load_config()
    if sha256(Path("config.yaml")) != CONFIG:
        raise ValueError("Configuration differs from the frozen protocol")
    if (out / "test.started").exists() or (out / "metrics.json").exists():
        raise FileExistsError("Never overwrite the final output")
    if args.finalize and PUBLIC.exists():
        raise FileExistsError("Final results already published. Use aggregate replay.")
    out.mkdir(parents=True, exist_ok=True)
    merged = ensure_merged(config, args.data_dir, args.input_dir)
    index = ensure_split(config, pl.read_parquet(merged, columns=KEYS), args.data_dir)
    counts = index.group_by("split").len()
    if dict(counts.iter_rows()) != SIZES:
        raise ValueError("Unexpected split")
    inputs, device = prepare(
        merged, index, args.frozen_dir, out, config, rehearsal_b0=args.rehearsal_b0
    )
    if not args.finalize:
        return
    write_json(
        out / "protocol.json",
        {
            "frozen_models": FROZEN,
            "thresholds": THRESHOLDS,
            "scores": SCORES,
            "encoder": ENCODER,
            "b0": sha256(out / "B0.ubj"),
            "config": CONFIG,
            "calibration_checks": CALIBRATION,
            "primary": "B2-M4",
            "bootstrap": config["bootstrap"],
            "seed": config["seed"],
        },
    )
    summary = evaluate_once(merged, index, out, inputs, device)
    render(summary, out)
    print("Final evaluation complete", summary["rows"], flush=True)


def replay(out, *, verify_only=False):
    """Read aggregate results and file hashes, never reload Test rows or run prediction."""
    path = out / "metrics.json"
    source = path if path.is_file() else PUBLIC
    if verify_only and not path.is_file():
        raise FileNotFoundError("Verification requires the original private output")
    summary = json.loads(source.read_text(encoding="utf-8"))
    if summary["evaluation_split"] != "test" or summary["config_sha256"] != CONFIG:
        raise ValueError("Wrong aggregate report")
    if PUBLIC.is_file() and sha256(source) != sha256(PUBLIC):
        raise ValueError("Published results differ from local metrics")
    if verify_only:
        check_hashes(out, summary["sha256"])
        print("Verified private output hashes without inference")
    else:
        out.mkdir(parents=True, exist_ok=True)
        if source != path:
            shutil.copyfile(source, path)
        render(summary, out)
        print("Replayed aggregate report without inference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-13"))
    parser.add_argument("--frozen-dir", type=Path, default=Path("artifacts/day-13-input"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rehearsal-b0", type=Path)
    mode.add_argument("--finalize", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.finalize or args.rehearsal_b0:
        experiment(args)
    else:
        replay(args.report_dir, verify_only=args.verify_only)


if __name__ == "__main__":
    main()
