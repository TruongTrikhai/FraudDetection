"""Train B2 and one independent extension per behavior group on the same rows."""

import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from fraud_detection.baselines import PREDICTION_KEYS, fit_encoder, fit_lightgbm, transform
from fraud_detection.behavior import feature_groups
from fraud_detection.bootstrap import paired_block_bootstrap
from fraud_detection.evaluate import action_costs, evaluate, total_cost
from fraud_detection.split import KEYS
from fraud_detection.threshold import select_threshold, threshold_curve


def model_groups() -> dict[str, list[str]]:
    return {"B2": [], **feature_groups()}


def design(train: pl.DataFrame) -> dict:
    """Freeze the raw vocabulary once. Only numeric history columns may be appended."""
    encoder = fit_encoder(train)
    groups = model_groups()
    additions = [col for names in groups.values() for col in names]
    if len(set(additions)) != len(additions) or set(additions).intersection(train.columns):
        raise ValueError("Feature groups overlap one another or the raw data")
    return {"encoder": encoder, "groups": groups}


def _matrix(
    raw: pl.DataFrame, history: pl.DataFrame, encoder: dict, extra: list[str]
) -> np.ndarray:
    if not extra:
        return transform(raw, encoder)
    columns = [*encoder["columns"], *extra]
    return transform(raw.hstack(history.select(extra)), {**encoder, "columns": columns})


def score_variants(
    train: pl.DataFrame,
    calibration: pl.DataFrame,
    history: pl.DataFrame,
    plan: dict,
    config: dict,
    directory: Path,
    *,
    verify_only: bool,
) -> pl.DataFrame:
    """Train sequentially, or reload each saved booster for an independent replay."""
    if train["TransactionDT"].max() >= calibration["TransactionDT"].min():
        raise ValueError("Train must strictly precede Calibration")
    expected = pl.concat([train.select(KEYS), calibration.select(KEYS)])
    if not history.select(KEYS).equals(expected):
        raise ValueError("History rows must exactly match Train and Calibration in order")
    h_train, h_cal = history.head(train.height), history.tail(calibration.height)
    predictions = calibration.select(PREDICTION_KEYS)
    for name, extra in plan["groups"].items():
        path = directory / f"{name}.txt"
        x_cal = _matrix(calibration, h_cal, plan["encoder"], extra)
        print(f"{name} · {x_cal.shape[1]} columns", flush=True)
        if verify_only:
            model = lgb.Booster(model_file=str(path))
            probabilities = model.predict(x_cal, num_threads=config["baseline"]["n_jobs"])
        else:
            x_train = _matrix(train, h_train, plan["encoder"], extra)
            probabilities = fit_lightgbm(x_train, train["isFraud"].to_numpy(), x_cal, config, path)
            del x_train
        predictions = predictions.with_columns(pl.Series(name, probabilities))
    return predictions


def compare_variants(predictions: pl.DataFrame, config: dict, raw_count: int) -> dict:
    """Compare the same selection procedure, and also score all variants at B2's cutoff."""
    y = predictions["isFraud"]
    amounts = predictions["TransactionAmt"]
    cm = config["cost_matrix"]
    approve, block = action_costs(y, amounts, cm)
    results = {}
    for name, extra in model_groups().items():
        scores = predictions[name].to_numpy()
        curve = threshold_curve(y, scores, amounts, cm)
        threshold = select_threshold(curve)
        m = evaluate(
            y, scores, amounts, cm, threshold=threshold, max_fpr=config["baseline"]["max_fpr"]
        )
        losses = np.where(scores >= threshold, block, approve)
        if not (
            math.isclose(losses.sum(), m["cost"]["total"], abs_tol=1e-8)
            and math.isclose(curve["cost"].min(), m["cost"]["total"], abs_tol=1e-8)
        ):
            raise ValueError(f"Cost mismatch for {name}")
        m["features"] = raw_count + len(extra)
        m["decision_sets"] = curve.height
        if name == "B2":
            reference = losses
            reference_threshold = threshold
            reference_cost = m["cost"]["total"]
        else:
            boot, _ = paired_block_bootstrap(
                predictions["TransactionDT"],
                reference,
                losses,
                seed=config["seed"],
                **config["bootstrap"],
            )
            m["savings_ci"] = boot["intervals"]["savings"]
            m["blocks"] = boot["blocks"]
        m["savings"] = reference_cost - m["cost"]["total"]
        m["cost_at_b2_threshold"] = total_cost(y, scores >= reference_threshold, amounts, cm)
        results[name] = m
    return results
