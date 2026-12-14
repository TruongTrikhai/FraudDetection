"""Reproduce the chronological split and descriptive audit from the Day 1 artifact."""

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from fraud_detection.config import load_config
from fraud_detection.eda import EDA_COLUMNS, render_report, summarize
from fraud_detection.ingest import build_parquet
from fraud_detection.split import KEYS, temporal_split


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_merged(config: dict, data_dir: Path, input_dir: Path) -> Path:
    """Reuse a verified Parquet or rebuild it from the competition in a fresh Kaggle session."""
    merged = data_dir / "merged.parquet"
    expected = config["merged_sha256"]
    if not merged.is_file():
        build_parquet(input_dir, merged, expected_sha256=expected)
    if sha256(merged) != expected:
        raise ValueError("Unexpected merged.parquet SHA-256. Check the Day 1 data and config.")
    return merged


def ensure_split(config: dict, keys: pl.DataFrame, data_dir: Path) -> pl.DataFrame:
    """Reconstruct the fixed chronological assignment from keys only, checking cached rows."""
    path = data_dir / "split_index.parquet"
    index = temporal_split(keys.select(KEYS), config)
    if path.exists():
        if not pl.read_parquet(path).equals(index):
            raise ValueError("Existing split_index differs from the configured chronological split")
    else:
        index.rechunk().write_parquet(path, compression="zstd", row_group_size=65_536)
    return index


def reproduce(config: dict, data_dir: Path, input_dir: Path, report_dir: Path) -> dict:
    merged = ensure_merged(config, data_dir, input_dir)
    expected = config["merged_sha256"]
    data = pl.read_parquet(merged, columns=EDA_COLUMNS)
    index = temporal_split(data, config)
    slices = summarize(data, index, config["min_frauds_per_split"])

    index_path = data_dir / "split_index.parquet"
    index.rechunk().write_parquet(index_path, compression="zstd", row_group_size=65_536)
    summary = {
        "merged_sha256": expected,
        "index_sha256": sha256(index_path),
        "target_shares": config["split"],
        "simulated_origin": config["simulated_origin"],
        "min_frauds_per_split": config["min_frauds_per_split"],
        "slices": slices,
    }
    for path, digest in ((merged, expected), (index_path, summary["index_sha256"])):
        path.with_suffix(".parquet.sha256").write_text(
            f"{digest}  {path.name}\n", encoding="utf-8", newline="\n"
        )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "eda.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    report = render_report(summary)
    (report_dir / "README.md").write_text(report, encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-02"))
    args = parser.parse_args()
    summary = reproduce(load_config(args.config), args.data_dir, args.input_dir, args.report_dir)
    print(render_report(summary))


if __name__ == "__main__":
    main()
