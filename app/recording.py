"""Publish a separate SQLite recording for each local run."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4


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
