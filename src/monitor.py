"""Compare weekly Calibration inputs with frozen Train distributions, without labels."""

import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from fraud_detection.config import load_config
from fraud_detection.day02 import ensure_merged, ensure_split
from fraud_detection.drift_report import write_reports
from fraud_detection.ingest import TEXT_FIELDS
from fraud_detection.split import KEYS

WEEK = 7 * 86400
PSI_LIMIT = 0.2
RARE_SHARE = 0.001
EXCLUDED = {*KEYS, "isFraud"}
CATEGORICAL = TEXT_FIELDS | {
    *(f"card{i}" for i in range(1, 7)),
    "addr1",
    "addr2",
    *(f"id_{i}" for i in range(12, 39)),
}


def read_inputs(config: dict, data_dir: Path, input_dir: Path) -> tuple[pl.DataFrame, int]:
    """Validate split membership with keys alone before projecting the development rows."""
    path = ensure_merged(config, data_dir, input_dir)
    keys = pl.read_parquet(path, columns=KEYS)
    index = ensure_split(config, keys, data_dir)
    dev = index.filter(pl.col("split").is_in(["train", "calibration"]))
    if not keys.head(dev.height).sort(KEYS).equals(dev.select(KEYS)):
        raise ValueError("Train and Calibration must form the verified Parquet prefix")
    columns = [name for name in pl.read_parquet_schema(path) if name != "isFraud"]
    frame = pl.read_parquet(path, columns=columns, n_rows=dev.height).sort(KEYS)
    if not frame.select(KEYS).equals(dev.select(KEYS)):
        raise ValueError("Unexpected membership or order in monitoring input")
    return frame.drop("TransactionID"), int((dev["split"] == "train").sum())


def weekly_windows(seconds: np.ndarray, origin: datetime) -> list[dict]:
    """Anchor half-open intervals at the first Calibration second, keeping ties together."""
    if not len(seconds) or (np.diff(seconds) < 0).any():
        raise ValueError("Expected sorted, non-empty Calibration timestamps")
    stop = int(seconds[-1]) + 1
    windows = []
    for start in range(int(seconds[0]), stop, WEEK):
        end = min(start + WEEK, stop)
        left, right = np.searchsorted(seconds, [start, end])
        if left == right:
            raise ValueError(f"No observations for week starting at offset {start}")
        windows.append(
            {
                "start": (origin + timedelta(seconds=start)).isoformat(),
                "end_exclusive": (origin + timedelta(seconds=end)).isoformat(),
                "partial": end - start < WEEK,
                "rows": int(right - left),
                "alerts": 0,
            }
        )
    return windows


def categorical_bins(values: pd.Series, n_train: int) -> np.ndarray:
    """Keep frequent Train levels, with separate codes for rare, unseen and missing."""
    counts = values.iloc[:n_train].value_counts()
    codes = counts.index.get_indexer(values)  # -1 for unseen
    rare = counts.index[counts < n_train * RARE_SHARE]
    codes[values.isin(rare)] = -2
    codes[values.isna()] = -3
    return codes


def numeric_bins(values: np.ndarray, n_train: int) -> np.ndarray:
    """Fit deciles once on Train, isolating repeated cuts such as a mass at zero."""
    if np.isinf(values).any():
        raise ValueError("Infinite numeric input")
    ref = values[:n_train]
    ref = ref[~np.isnan(ref)]
    if ref.size:
        cuts = np.quantile(ref, np.arange(1, 10) / 10, method="inverted_cdf")
        levels, counts = np.unique(cuts, return_counts=True)
        # A repeated cut gets its own bin. Keep values outside the Train range distinct.
        lower = np.nextafter(np.append(levels[counts > 1], ref.min()), -np.inf)
        edges = np.unique(np.concatenate((lower, levels, [ref.max()])))
        codes = np.searchsorted(edges, values, side="left")
    else:
        codes = np.zeros(len(values), dtype=int)
    codes[np.isnan(values)] = -1
    return codes


def exceeds_limit(psi: float) -> bool:
    # Evidently's built-in decision uses >=. The project requires a strict comparison.
    return psi > PSI_LIMIT


def measure(series: pl.Series, n_train: int, weeks: list[dict]) -> dict:
    """Use Evidently on fixed bins for PSI and on observed numeric values for W1."""
    from evidently import ColumnType
    from evidently.legacy.calculations.stattests import psi_stat_test, wasserstein_stat_test

    categorical = series.name in CATEGORICAL or series.dtype == pl.String
    if categorical:
        values = pd.Series(series.to_numpy())
        bins = categorical_bins(values, n_train)
    else:
        values = pd.Series(series.cast(pl.Float64).to_numpy())
        bins = numeric_bins(values.to_numpy(), n_train)
    codes = pd.Series(bins)
    ref = values.iloc[:n_train].dropna()
    results = []
    left = n_train
    for week in weeks:
        right = left + week["rows"]
        # Passing codes as categories prevents re-binning with the current week's data.
        psi = psi_stat_test(
            codes.iloc[:n_train], codes.iloc[left:right], ColumnType.Categorical, PSI_LIMIT
        ).drift_score
        observed = values.iloc[left:right].dropna()
        raw = normalized = None
        if not categorical and len(ref) and len(observed):
            normalized = float(
                wasserstein_stat_test(
                    ref, observed, ColumnType.Numerical, threshold=None
                ).drift_score
            )
            # Undo Evidently 0.7.23's normalization to expose W1 in the original units.
            raw = normalized * max(float(np.std(ref)), 0.001)
        results.append(
            {
                "psi": float(psi),
                "alert": exceeds_limit(float(psi)),
                "wasserstein": raw,
                "normalized": normalized,
                "missing": 1 - len(observed) / week["rows"],
                "unseen": float((bins[left:right] == -1).mean()) if categorical else None,
            }
        )
        left = right
    return {
        "name": series.name,
        "kind": "category" if categorical else "number",
        "train_missing": 1 - len(ref) / n_train,
        "weeks": results,
    }


def monitor(frame: pl.DataFrame, n_train: int, origin: datetime) -> dict:
    """Aggregate only feature-level statistics. Never fit, score or inspect labels."""
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["EVIDENTLY_DO_NOT_TRACK"] = "1"
    os.environ["ITERATIVE_DO_NOT_TRACK"] = "1"
    import evidently

    times = frame["TransactionDT"]
    if not 0 < n_train < frame.height or times.null_count() or not times.is_sorted():
        raise ValueError("Expected non-empty chronological Train and Calibration")
    if times[n_train - 1] >= times[n_train]:
        raise ValueError("Train and Calibration timestamps overlap")
    weeks = weekly_windows(times.slice(n_train).to_numpy(), origin)
    features = []
    for name in frame.columns:
        if name in EXCLUDED:
            continue
        feature = measure(frame[name], n_train, weeks)
        for week, stats in zip(weeks, feature["weeks"], strict=True):
            week["alerts"] += int(stats["alert"])
        features.append(feature)
    if not features:
        raise ValueError("No input features to monitor")
    return {
        "evidently": evidently.__version__,
        "threshold": PSI_LIMIT,
        "rare_share": RARE_SHARE,
        "reference_rows": n_train,
        "calibration_rows": frame.height - n_train,
        "weeks": weeks,
        "features": features,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-19"))
    args = parser.parse_args()
    config = load_config(args.config)
    frame, n_train = read_inputs(config, args.data_dir, args.input_dir)
    print(f"Train {n_train:,} | Calibration {frame.height - n_train:,}")
    report = monitor(frame, n_train, datetime.fromisoformat(config["simulated_origin"]))
    output = args.report_dir
    output.mkdir(parents=True, exist_ok=True)
    write_reports(report, output)
    for i, week in enumerate(report["weeks"], 1):
        print(f"Tuần {i} | {week['rows']:,} giao dịch | {week['alerts']} cảnh báo PSI")


if __name__ == "__main__":
    main()
