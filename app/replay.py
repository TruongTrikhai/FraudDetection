"""Ordered, label-free playback of the immutable Kaggle actions over a local FastAPI route."""

import json
import sqlite3
from contextlib import closing
from math import log, log1p
from pathlib import Path
from threading import Lock
from typing import Annotated
from uuid import uuid4

import numpy as np
import polars as pl
from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from app.decision_engine import decide_three
from app.explainer import summarize
from app.feature_store import RAW_FIELDS
from app.schemas import MODEL_FIELDS
from app.scoring import MANIFEST, ROOT
from fraud_detection.baselines import transform
from fraud_detection.config import load_config
from fraud_detection.day02 import ensure_split, sha256
from fraud_detection.split import KEYS
from src.monitor import numeric_bins

BATCH = 256
WIRE = [*KEYS, "TransactionAmt"]
ACTIONS = ("APPROVE", "STEP_UP", "BLOCK")


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    TransactionDT: int
    TransactionID: int
    TransactionAmt: float


def load_stream(data_dir: Path, directory: Path, limit: int | None):
    """Read only label-free columns. Match every frozen key and amount before playback."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    frozen = directory / "actions.parquet"
    merged = data_dir / "merged.parquet"
    config_path = ROOT / "config.yaml"
    if sha256(config_path) != manifest["config_sha256"]:
        raise ValueError("Configuration differs from Day 13")
    config = load_config(config_path)
    if sha256(frozen) != manifest["sha256"][frozen.name]:
        raise ValueError("Kaggle action checksum mismatch")
    if sha256(merged) != config["merged_sha256"]:
        raise ValueError("Unexpected merged.parquet SHA-256")
    index = ensure_split(config, pl.read_parquet(merged, columns=KEYS), data_dir)
    test = index.filter(pl.col("split") == "test").select(KEYS)
    saved = pl.read_parquet(frozen, columns=[*WIRE, "tuned", "platt", "M4"])
    if not saved.select(KEYS).equals(test) or len(test) != manifest["rows"]:
        raise ValueError("Test membership or order differs from the frozen action stream")
    if limit is not None:
        if not 1 <= limit <= len(saved):
            raise ValueError("Limit must be between one and the size of Test")
        saved = saved.head(limit)
    clock = saved["TransactionDT"]
    inputs = (
        pl.scan_parquet(merged)
        .filter(pl.col("TransactionDT").is_between(clock[0], clock[-1]))
        .select(RAW_FIELDS)
        .sort(KEYS)
        .head(len(saved))
        .collect()
    )
    if not inputs.select(WIRE).equals(saved.select(WIRE)):
        raise ValueError("Event keys or amounts differ from Kaggle")
    decisions = decide_three(
        saved["platt"].to_numpy(),
        saved["TransactionAmt"].to_numpy(),
        config["cost_matrix"],
        config["step_up"],
    )
    if not np.array_equal(saved["M4"].to_numpy(), decisions):
        raise ValueError("M4 action mismatch")
    # Use identical Train-only binning to Day 19. No reference amounts go to the browser.
    train = index.filter(pl.col("split") == "train")
    amounts = (
        pl.scan_parquet(merged)
        .filter(pl.col("TransactionDT") <= train["TransactionDT"][-1])
        .select("TransactionAmt")
        .collect()["TransactionAmt"]
        .to_numpy()
    )
    codes = numeric_bins(
        np.concatenate([amounts, saved["TransactionAmt"].to_numpy()]).astype(float), len(train)
    )
    reference = np.bincount(codes[: len(train)]).tolist()
    stream = inputs.with_columns(
        saved["tuned"], saved["platt"], saved["M4"], pl.Series("bucket", codes[len(train) :])
    )
    return stream, reference


def blocked_shap(stream: pl.DataFrame, data_dir: Path, directory: Path, model) -> dict:
    """Explain frozen blocks only, checking additivity against the saved raw probabilities."""
    blocked = stream.filter(pl.col("M4") == "BLOCK")
    if not len(blocked):
        return {}
    data = (
        pl.scan_parquet(data_dir / "merged.parquet")
        .select("TransactionID", *MODEL_FIELDS)
        .join(blocked.select(KEYS).lazy(), on=KEYS, how="semi")
        .sort(KEYS)
        .collect()
    )
    if not data.select(WIRE).equals(blocked.select(WIRE)):
        raise ValueError("Blocked features are not aligned with the saved actions")
    encoder = json.loads((directory / "encoder.json").read_text(encoding="utf-8"))
    matrix = transform(data, encoder)
    contributions = model.predict(matrix, pred_contrib=True, num_threads=4)
    result = {}
    for key, probability, row in zip(
        blocked["TransactionID"], blocked["tuned"], contributions, strict=True
    ):
        margin = log(probability) - log1p(-probability)
        result[key] = summarize(MODEL_FIELDS, row, margin).model_dump_json()
    return result


def new_run(folder: Path, total: int, reference: list[int]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"run-{uuid4().hex}.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE run (total INTEGER, reference TEXT, status TEXT)")
        db.execute("INSERT INTO run VALUES (?, ?, 'running')", (total, json.dumps(reference)))
        db.execute(
            "CREATE TABLE events (seq INTEGER PRIMARY KEY, id INTEGER UNIQUE, second INTEGER, "
            "amount REAL, raw REAL, probability REAL, action TEXT, prior_hour INTEGER, "
            "bucket INTEGER, explanation TEXT)"
        )
    pointer = path.with_suffix(".tmp")
    pointer.write_text(path.name, encoding="ascii")
    pointer.replace(folder / "current.txt")
    return path


def finish(path: Path, status: str):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE run SET status=?", (status,))


def attach_replay(api: FastAPI, stream: pl.DataFrame, explanations: dict, path: Path):
    """Only the simulator's private API exposes this route. Never retry a partial Redis write."""
    lock = Lock()
    cursor = 0
    failed = False

    @api.post("/replay")
    def accept(events: Annotated[list[Event], Body(min_length=1, max_length=BATCH)]):
        nonlocal cursor, failed
        with lock:
            if failed:
                raise HTTPException(503, "REPLAY_ABORTED")
            batch = stream.slice(cursor, len(events))
            wire = [(e.TransactionDT, e.TransactionID, e.TransactionAmt) for e in events]
            if wire != batch.select(WIRE).rows():
                raise HTTPException(409, "UNEXPECTED_REPLAY_EVENT")
            try:
                history = api.state.store.process_batch(batch.select(RAW_FIELDS))
                if not history.select(KEYS).equals(batch.select(KEYS)):
                    raise ValueError("History order mismatch")
                rows = []
                for i, event in enumerate(batch.iter_rows(named=True)):
                    key = event["TransactionID"]
                    explanation = explanations[key] if event["M4"] == "BLOCK" else None
                    rows.append(
                        (
                            cursor + i + 1,
                            key,
                            event["TransactionDT"],
                            event["TransactionAmt"],
                            event["tuned"],
                            event["platt"],
                            event["M4"],
                            history["uid_txn_count_1h"][i],
                            event["bucket"],
                            explanation,
                        )
                    )
                with closing(sqlite3.connect(path)) as db, db:
                    db.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
            except Exception as exc:
                failed = True
                raise HTTPException(503, "REPLAY_ABORTED") from exc
            cursor += len(batch)
            return {"accepted": len(batch), "position": cursor}
