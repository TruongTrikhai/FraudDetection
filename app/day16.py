"""Compare the HTTP contract to the frozen Kaggle Calibration outputs, without labels."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from app.day14 import temporary_store
from app.feature_store import connect
from app.main import create_app
from app.schemas import MODEL_FIELDS, History, Transaction
from app.scoring import artifact_dir
from fraud_detection.baselines import transform
from fraud_detection.behavior import behavior_features
from fraud_detection.config import load_config
from fraud_detection.day02 import ensure_split, sha256
from fraud_detection.split import KEYS
from fraud_detection.uid import with_uid

ROWS = 256
TOLERANCE = 1e-12


def calibration_prefix(
    data_dir: Path, directory: Path, *, rows: int | None = ROWS
) -> tuple[pl.DataFrame, pl.DataFrame]:
    config = load_config()
    merged = data_dir / "merged.parquet"
    if sha256(merged) != config["merged_sha256"]:
        raise ValueError("Unexpected merged.parquet SHA-256")
    index = ensure_split(config, pl.read_parquet(merged, columns=KEYS), data_dir)
    keys = index.filter(pl.col("split") == "calibration").select(KEYS)
    if rows is None:
        rows = keys.height
    if not 0 < rows <= keys.height:
        raise ValueError("Invalid Calibration prefix length")
    keys = keys.head(rows)
    expected = pl.read_parquet(
        directory / "calibration/decisions.parquet",
        columns=[*KEYS, "tuned", "platt", "M4"],
        n_rows=rows,
    )
    if not expected.select(KEYS).equals(keys):
        raise ValueError("Expected the frozen Calibration prefix")
    events = (
        pl.scan_parquet(merged)
        .filter(
            pl.col("TransactionDT").is_between(keys["TransactionDT"][0], keys["TransactionDT"][-1])
        )
        .select("TransactionID", *MODEL_FIELDS)
        .sort(KEYS)
        .head(rows)
        .collect()
    )
    if not events.select(KEYS).equals(keys):
        raise ValueError("Raw inputs do not match the Calibration keys")
    return events, expected


def verify_api(
    directory: Path, events: pl.DataFrame, expected: pl.DataFrame
) -> tuple[dict, list[dict]]:
    history = behavior_features(with_uid(events)).select(*History.model_fields)
    responses = []
    with connect() as client, temporary_store(client) as store, TemporaryDirectory() as logs:
        api = create_app(directory=directory, store=store, log_dir=Path(logs))
        with TestClient(api) as session:
            session.get("/health").raise_for_status()
            # Verify every encoded input, even columns not used by a tree split.
            encoder = json.loads((directory / "encoder.json").read_text(encoding="utf-8"))
            online = np.vstack(
                [
                    api.state.scorer.encode(
                        Transaction.model_validate(row).model_dump(exclude_none=True)
                    )
                    for row in events.iter_rows(named=True)
                ]
            )
            np.testing.assert_array_equal(online, transform(events, encoder))
            for row in events.iter_rows(named=True):
                response = session.post("/score", json=row)
                response.raise_for_status()
                responses.append(response.json())

    errors = {}
    for name, reference in (("raw_probability", "tuned"), ("fraud_probability", "platt")):
        delta = np.asarray([r[name] for r in responses]) - expected[reference].to_numpy()
        error = float(np.abs(delta).max())
        if not error < TOLERANCE:
            raise ValueError(f"Calibration parity failed for {name}")
        errors[name] = error
    if [r["TransactionID"] for r in responses] != expected["TransactionID"].to_list():
        raise ValueError("API returned a different transaction ID")
    actions = [r["action"] for r in responses]
    if actions != expected["M4"].to_list():
        raise ValueError("M4 decision mismatch")
    if [r["history"] for r in responses] != history.to_dicts():
        raise ValueError("Redis history mismatch")
    summary = {
        "split": "calibration",
        "rows": len(responses),
        "model_inputs_per_row": len(MODEL_FIELDS),
        "max_abs_error": errors,
        "tolerance_exclusive": TOLERANCE,
        "matched_actions": dict(Counter(actions)),
        "history_rows_matched": len(responses),
    }
    return summary, responses


def verify(directory: Path, events: pl.DataFrame, expected: pl.DataFrame) -> dict:
    summary, _ = verify_api(directory, events, expected)
    return summary


def reproduce(data_dir: Path, report_dir: Path) -> None:
    directory = artifact_dir()
    result = verify(directory, *calibration_prefix(data_dir, directory))
    report = (
        "# Ngày 16 · Kiểm tra API với Kaggle\n\n"
        f"Cả {result['rows']} giao dịch đầu Calibration khớp dữ liệu mã hóa, "
        "quyết định M4 và các trường lịch sử.\n\n"
        f"Sai số lớn nhất trước Platt là {result['max_abs_error']['raw_probability']:.12g}, "
        f"sau Platt là {result['max_abs_error']['fraud_probability']:.12g}.\n"
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "api.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    (report_dir / "README.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    reproduce(args.data_dir, args.report_dir)
