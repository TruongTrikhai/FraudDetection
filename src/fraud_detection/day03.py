"""Build per-transaction UIDs and audit their quality on Train and Calibration."""

import argparse
import json
from pathlib import Path

import polars as pl

from fraud_detection.config import load_config
from fraud_detection.day02 import ensure_merged, sha256
from fraud_detection.split import KEYS, temporal_split
from fraud_detection.uid import UID_FIELDS, with_uid
from fraud_detection.uid_quality import CHECK_FIELDS, audit_uids, render_report


def reproduce(config: dict, data_dir: Path, input_dir: Path, report_dir: Path) -> dict:
    merged = ensure_merged(config, data_dir, input_dir)
    # Select only the attributes used to build and audit the key. No labels are loaded.
    columns = list(dict.fromkeys([*KEYS, *UID_FIELDS, *CHECK_FIELDS]))
    data = pl.read_parquet(merged, columns=columns)
    index_path = data_dir / "split_index.parquet"
    index = temporal_split(data.select(KEYS), config)
    if index_path.exists():
        if not pl.read_parquet(index_path).equals(index):
            raise ValueError("Existing split_index differs from the configured chronological split")
    else:
        index.rechunk().write_parquet(index_path, compression="zstd", row_group_size=65_536)

    tagged = index.select(*KEYS, "split").join(
        with_uid(data), on=KEYS, how="inner", validate="1:1", maintain_order="left"
    )
    if tagged.height != index.height:
        raise ValueError("Missing transactions in the UID index")
    summary = audit_uids(tagged)
    uid_path = data_dir / "uid_index.parquet"
    tagged.select(*KEYS, "uid").rechunk().write_parquet(
        uid_path, compression="zstd", row_group_size=65_536
    )
    summary.update(
        merged_sha256=config["merged_sha256"],
        index_sha256=sha256(index_path),
        uid_sha256=sha256(uid_path),
    )
    for path, key in (
        (merged, "merged_sha256"),
        (index_path, "index_sha256"),
        (uid_path, "uid_sha256"),
    ):
        path.with_suffix(".parquet.sha256").write_text(
            f"{summary[key]}  {path.name}\n", encoding="utf-8", newline="\n"
        )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "uid_quality.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    (report_dir / "README.md").write_text(render_report(summary), encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-03"))
    args = parser.parse_args()
    summary = reproduce(load_config(args.config), args.data_dir, args.input_dir, args.report_dir)
    print(render_report(summary))


if __name__ == "__main__":
    main()
