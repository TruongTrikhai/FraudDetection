"""Read-only helpers for the local Streamlit replay."""

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from app.decision_engine import decide_three, expected_costs

ACTIONS = {"APPROVE": "Approve", "STEP_UP": "Step up", "BLOCK": "Block"}


def current_run(directory: Path) -> Path:
    name = (directory / "current.txt").read_text(encoding="ascii").strip()
    if not re.fullmatch("run-[0-9a-f]{32}[.]sqlite3", name):
        raise ValueError("Invalid replay pointer")
    return directory / name


def _connect(path: Path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def status(path: Path) -> str:
    with closing(_connect(path)) as db:
        return db.execute("SELECT status FROM run").fetchone()[0]


def snapshot(path: Path):
    """Read one consistent snapshot without exposing original IDs to the dashboard."""
    with closing(_connect(path)) as db:
        db.execute("BEGIN")
        total, reference, state = db.execute("SELECT total, reference, status FROM run").fetchone()
        events = pd.read_sql_query(
            "SELECT seq, second, amount, raw, probability, action, prior_hour, bucket, "
            "explanation FROM events ORDER BY seq",
            db,
            index_col="seq",
        )
    if len(events) > total or (state == "complete" and len(events) != total):
        raise ValueError("Replay size mismatch")
    if not np.array_equal(events.index, np.arange(1, len(events) + 1)):
        raise ValueError("Incomplete sequence")
    return events, total, json.loads(reference), state


def compare_costs(events: pd.DataFrame, matrix: dict, step_up: dict):
    """Compare both sets of actions under the same hypothetical costs, without outcomes."""
    p = events["probability"].to_numpy()
    amount = events["amount"].to_numpy()
    costs = expected_costs(p, amount, matrix, step_up)
    alternative = decide_three(p, amount, matrix, step_up)
    original = events["action"].to_numpy()
    old = sum(costs[a][original == a].sum() for a in ACTIONS)
    new = sum(costs[a][alternative == a].sum() for a in ACTIONS)
    return {
        "actions": alternative,
        "changed": int((original != alternative).sum()),
        "costs": costs,
        "current_cost": float(old),
        "scenario_cost": float(new),
    }


def amount_psi(reference, buckets):
    """PSI on Train bins, using Day 19's Evidently zero-share convention."""
    base = np.array(reference, dtype=float)
    current = np.bincount(buckets, minlength=len(base))
    base = np.pad(base, (0, len(current) - len(base)))
    if not base.sum() or not current.sum():
        raise ValueError("PSI needs observations on both sides")

    def smooth(values):
        positive = values[values > 0].min()
        return np.where(values > 0, values, positive / 1e6 if positive <= 0.0001 else 0.0001)

    p, q = base / base.sum(), current / current.sum()
    present = (base + current) > 0
    a, b = smooth(p[present]), smooth(q[present])
    return float(np.sum((a - b) * np.log(a / b))), p, q
