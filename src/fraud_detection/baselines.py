"""Raw-feature baselines shared by the Kaggle run and synthetic tests."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier, build_info

from fraud_detection.split import KEYS, validate_split

EXCLUDED = {"TransactionID", "isFraud", "split", "simulated_at", "uid"}
PREDICTION_KEYS = [*KEYS, "TransactionAmt", "isFraud"]
MODELS = {"B0": "XGBoost", "B1": "LightGBM"}


def read_slice(merged: Path, index: pl.DataFrame, name: str) -> pl.DataFrame:
    """Read one development range so tuning can finish before loading Calibration."""
    if name not in {"train", "calibration"}:
        raise ValueError("Only Train and Calibration are development data")
    validate_split(index, index.height)
    expected = index.filter(pl.col("split") == name).select(KEYS)
    start, end = expected["TransactionDT"][0], expected["TransactionDT"][-1]
    part = (
        pl.scan_parquet(merged)
        .filter(pl.col("TransactionDT").is_between(start, end))
        .sort(KEYS)
        .collect()
    )
    if not part.select(KEYS).equals(expected):
        raise ValueError(f"{name} keys do not match split_index")
    if set(part["isFraud"].unique().to_list()) != {0, 1}:
        raise ValueError(f"{name} must have both classes and no missing labels")
    return part


def read_development(merged: Path, index: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Select only the chronological Train and Calibration ranges, before encoding anything."""
    return read_slice(merged, index, "train"), read_slice(merged, index, "calibration")


def fit_encoder(train: pl.DataFrame) -> dict:
    """Learn stable lexical codes from observed training strings, never global category IDs."""
    columns = [name for name in train.columns if name not in EXCLUDED]
    categories = {}
    for name in columns:
        if not train.schema[name].is_numeric():
            categories[name] = train[name].cast(pl.String).drop_nulls().unique().sort().to_list()
    return {"columns": columns, "categories": categories}


def transform(frame: pl.DataFrame, encoder: dict) -> np.ndarray:
    """Return a float32 matrix. Missing and unseen string levels both become NaN."""
    expressions = []
    for name in encoder["columns"]:
        values = encoder["categories"].get(name)
        col = pl.col(name)
        if values is not None:
            codes = {value: i for i, value in enumerate(values)}
            col = col.cast(pl.String).replace_strict(codes, default=None, return_dtype=pl.Float32)
        expressions.append(col.cast(pl.Float32).alias(name))
    return frame.select(expressions).to_numpy(order="c")


def lightgbm_device(config: dict) -> dict:
    """Use the GPU trainer in the Linux LightGBM wheel. Never retry on CPU."""
    if config.get("train_device") == "gpu":
        return {"device_type": "gpu", "gpu_platform_id": 0, "gpu_device_id": 0}
    return {}


def fit_lightgbm(
    x_train: np.ndarray, y_train: np.ndarray, x_cal: np.ndarray, config: dict, path: Path
) -> np.ndarray:
    """Use the same LightGBM training recipe for B1, B2 and its extensions."""
    threads = config["baseline"]["n_jobs"]
    model = LGBMClassifier(
        random_state=config["seed"], n_jobs=threads, verbosity=-1, **lightgbm_device(config)
    )
    model.fit(x_train, y_train)
    model.booster_.save_model(str(path))
    return model.booster_.predict(x_cal, num_threads=threads)


def fit_predict(
    train: pl.DataFrame, calibration: pl.DataFrame, config: dict, output: Path
) -> tuple[pl.DataFrame, dict]:
    """Fit classifiers sequentially without validation, tuning or early stopping."""
    if train["TransactionDT"].max() >= calibration["TransactionDT"].min():
        raise ValueError("Train must strictly precede Calibration")
    encoder = fit_encoder(train)
    x_train = transform(train, encoder)
    y_train = train["isFraud"].to_numpy()
    x_cal = transform(calibration, encoder)
    common = {"random_state": config["seed"], "n_jobs": config["baseline"]["n_jobs"]}
    output.mkdir(exist_ok=True, parents=True)
    predictions = calibration.select(PREDICTION_KEYS)

    print("B0: XGBoost", flush=True)
    gpu = config.get("train_device") == "gpu"
    if gpu and not build_info().get("USE_CUDA"):
        raise RuntimeError("Need a CUDA-enabled XGBoost build")
    b0 = XGBClassifier(**common, **({"device": "cuda:0", "tree_method": "hist"} if gpu else {}))
    b0.fit(x_train, y_train)
    if gpu:
        used = json.loads(b0.get_booster().save_config())["learner"]["generic_param"]["device"]
        if not used.startswith("cuda"):
            raise RuntimeError("XGBoost fell back to CPU")
    b0.save_model(output / "B0.ubj")
    predictions = predictions.with_columns(pl.Series("B0", b0.predict_proba(x_cal)[:, 1]))
    del b0

    print("B1: LightGBM", flush=True)
    scores = fit_lightgbm(x_train, y_train, x_cal, config, output / "B1.txt")
    return predictions.with_columns(pl.Series("B1", scores)), encoder
