"""Run the three-action simulation on the same forward Calibration rows as Day 11."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from app import day11
from app.decision_engine import decide, decide_three
from fraud_detection import day10
from fraud_detection.calibration import apply_calibrator
from fraud_detection.calibration_gpu import GPUCalibrator
from fraud_detection.config import load_config, validate_step_up
from fraud_detection.day02 import sha256
from fraud_detection.evaluate import action_costs
from fraud_detection.sensitivity import compare_losses, describe_policy, simulation_loss
from fraud_detection.sensitivity_report import plot_grid, report
from fraud_detection.threshold import select_threshold, threshold_curve

BASES = (2, 5, 10)
MARGINS = (0.10, 0.15, 0.20)
RATES = (0.50, 0.70, 0.90)


def sensitivity_grid(warmup, table, baseline_actions, config):
    """Vary assumptions together, then reprice the original actions without adapting them."""
    p = table["platt"].to_numpy()
    amount = table["TransactionAmt"].to_numpy()
    labels = table["isFraud"].to_numpy()
    frozen_m3 = table["platt_m3_block"].to_numpy()
    rows = []
    for base, margin in product(BASES, MARGINS):
        cm = config["cost_matrix"] | {
            "false_positive_base": base,
            "false_positive_amount_rate": margin,
        }
        threshold = select_threshold(
            threshold_curve(warmup["isFraud"], warmup["platt"], warmup["TransactionAmt"], cm)
        )
        m3_block = decide(p, amount, cm) == "BLOCK"
        approve, block = action_costs(labels, amount, cm)
        m2 = np.where(p >= threshold, block, approve)
        m3 = np.where(m3_block, block, approve)
        fixed_m3 = np.where(frozen_m3, block, approve)
        for r in RATES:
            su = config["step_up"] | {"r": r}
            choices = decide_three(p, amount, cm, su)
            m4 = simulation_loss(choices, approve, block, su)
            fixed_m4 = simulation_loss(baseline_actions, approve, block, su)
            rows.append(
                {
                    "base": base,
                    "margin": margin,
                    "r": r,
                    "threshold_m2": threshold,
                    "m2": float(m2.sum()),
                    "step_up": int((choices == "STEP_UP").sum()),
                    **compare_losses(table["TransactionDT"], m3, m4, config),
                    "frozen_m3": float(fixed_m3.sum()),
                    "frozen_m4": float(fixed_m4.sum()),
                    "frozen_savings": float((fixed_m3 - fixed_m4).sum()),
                }
            )
    return rows


def evaluate(data, config, *, trainer=None, saved=None):
    su = config.get("step_up")
    validate_step_up(su)
    cm = config["cost_matrix"]
    previous, table = day11.evaluate(data, config, trainer=trainer, saved=saved)
    n = previous["warmup_rows"]
    warmup = data.head(n)
    scores = apply_calibrator(previous["platt_models"][0], warmup["lightgbm"])
    warmup = warmup.with_columns(pl.Series("platt", scores))

    actions = decide_three(table["platt"], table["TransactionAmt"], cm, su)
    approve, block = action_costs(table["isFraud"], table["TransactionAmt"], cm)
    m3 = table["platt_m3_loss"].to_numpy()
    m4 = simulation_loss(actions, approve, block, su)
    baseline = {
        "threshold_m2": previous["platt"]["threshold"],
        "m2": previous["platt"]["m2"]["cost"]["total"],
        **compare_losses(table["TransactionDT"], m3, m4, config),
        **describe_policy(table, actions, approve, block, m3, m4, su),
    }
    result = {
        key: previous[key]
        for key in (
            "source",
            "evaluation_split",
            "cost_matrix",
            "calibration_rows",
            "warmup_rows",
            "evaluated_rows",
            "evaluated_frauds",
            "platt_models",
        )
    }
    result.update(
        {
            "step_up": su,
            "bootstrap": {**config["bootstrap"], "seed": config["seed"]},
            "simulation": True,
            "baseline": baseline,
            "grid": sensitivity_grid(warmup, table, actions, config),
        }
    )
    decisions = table.select(
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        "isFraud",
        "fold",
        "platt",
        "platt_m2_block",
        "platt_m3_block",
        "platt_m2_loss",
        "platt_m3_loss",
        pl.Series("m4_action", actions),
        pl.Series("m4_simulated_loss", m4),
    )
    return result, decisions


def run(data, config, out, *, trainer=None):
    manifest = out / "metrics.json"
    table = out / "decisions.parquet"
    grid = out / "sensitivity.csv"
    image = out / "sensitivity.png"
    document = out / "sensitivity.md"
    files = (table, grid, image, document)
    if trainer is None:
        saved = day10._read(manifest)
        for path in files:
            if sha256(path) != saved["sha256"][path.name]:
                raise ValueError(f"Hash mismatch for {path.name}")
        result, decisions = evaluate(data, config, saved=saved["platt_models"])
        assert_frame_equal(decisions, pl.read_parquet(table), abs_tol=1e-12, rel_tol=0)
        result["fit_device"] = saved["fit_device"]
    else:
        out.mkdir(parents=True, exist_ok=True)
        result, decisions = evaluate(data, config, trainer=trainer)
        result["fit_device"] = trainer.device
        decisions.write_parquet(table, compression="zstd")
        pl.DataFrame(result["grid"]).write_csv(grid)
        plot_grid(result, image)
        document.write_text(report(result), encoding="utf-8", newline="\n")
    result["sha256"] = {p.name: sha256(p) for p in files}
    if trainer is None:
        if not day10._matches(result, saved) or report(result) != document.read_text(
            encoding="utf-8"
        ):
            raise ValueError("Sensitivity replay mismatch")
        assert_frame_equal(pl.DataFrame(result["grid"]), pl.read_csv(grid), abs_tol=1e-9, rel_tol=0)
    else:
        day10._write(manifest, result)
        (out / "README.md").write_text(
            report(result) + f"\nPlatt training GPU · {trainer.device}\n",
            encoding="utf-8",
            newline="\n",
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--day09-dir", type=Path, default=Path("artifacts/day-09-gpu"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-12"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    validate_step_up(config.get("step_up"))
    data = day10.load_calibration(args.day09_dir, config, args.data_dir, args.input_dir)
    trainer = None if args.verify_only else GPUCalibrator()
    if trainer:
        print("Platt GPU", trainer.device, flush=True)
    result = run(data, config, args.report_dir, trainer=trainer)
    print(report(result))


if __name__ == "__main__":
    main()
