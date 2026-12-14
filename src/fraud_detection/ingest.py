"""Merge the two IEEE-CIS training tables without reading competition test files."""

import argparse
import csv
import hashlib
import tempfile
from pathlib import Path

import polars as pl

from fraud_detection.config import load_config

KEY = "TransactionID"
TRANSACTION_FIELDS = {
    KEY: pl.Int64,
    "TransactionDT": pl.Int64,
    "TransactionAmt": pl.Float32,
    "isFraud": pl.UInt8,
}
TEXT_FIELDS = {
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    *(f"M{i}" for i in range(1, 10)),
    *(f"id_{i}" for i in (12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38)),
}


def _read_table(path: Path, required: set[str]) -> pl.DataFrame:
    # Late non-null values in sparse columns can mislead CSV type inference.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream), [])
    if missing := required.difference(columns):
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    if len(columns) != len(set(columns)):
        raise ValueError(f"{path.name}: duplicate column names")

    schema = {
        name: pl.String if name in TEXT_FIELDS else TRANSACTION_FIELDS.get(name, pl.Float32)
        for name in columns
    }
    frame = pl.read_csv(path, schema=schema, null_values=["NaN", "nan"], glob=False)
    if frame[KEY].null_count() or frame[KEY].n_unique() != frame.height:
        raise ValueError(f"{path.name}: {KEY} must be unique and non-null")
    return frame


def merge_training_data(input_dir: Path) -> pl.DataFrame:
    """Keep input transaction order and preserve missing identity values as null."""
    tx = _read_table(input_dir / "train_transaction.csv", set(TRANSACTION_FIELDS))
    if tx.is_empty() or any(tx[name].null_count() for name in TRANSACTION_FIELDS):
        raise ValueError("Expected transactions with non-null ID, time, amount and label")
    if not tx["isFraud"].is_in([0, 1]).all():
        raise ValueError("isFraud must be binary")
    if not tx["TransactionAmt"].is_finite().all() or tx["TransactionAmt"].min() < 0:
        raise ValueError("TransactionAmt must be finite and non-negative")

    identity = _read_table(input_dir / "train_identity.csv", {KEY})
    if overlap := (set(tx.columns) & set(identity.columns)) - {KEY}:
        raise ValueError(f"Unexpected shared columns: {sorted(overlap)}")
    merged = tx.join(identity, on=KEY, how="left", maintain_order="left")
    if not merged[KEY].equals(tx[KEY]):
        raise ValueError("Join changed transaction IDs or row order")

    # Each column has its own dictionary, independent of other columns in this process.
    return merged.rechunk().with_columns(
        pl.col(name).cast(pl.Categorical(name)) for name in merged.columns if name in TEXT_FIELDS
    )


def build_parquet(input_dir: Path, output: Path, expected_sha256: str | None = None) -> str:
    """Publish only a completed file, leaving the previous version intact on failure."""
    frame = merge_training_data(input_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        candidate = Path(staging) / output.name
        frame.write_parquet(candidate, compression="zstd", row_group_size=65_536)
        with candidate.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"Parquet SHA-256 mismatch: expected {expected_sha256}, got {digest}")
        candidate.replace(output)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/interim/merged.parquet"))
    parser.add_argument("--expected-sha256", help="Require a byte-for-byte match with a prior run")
    args = parser.parse_args()
    load_config(args.config)
    digest = build_parquet(args.input_dir, args.output, args.expected_sha256)
    print(f"{digest}  {args.output}")


if __name__ == "__main__":
    main()
