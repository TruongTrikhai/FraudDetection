"""Synthetic transactions for Compose and Spaces. No trained model or Kaggle inputs."""

import json
import math
import os
import random
import secrets
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from app.decision_engine import decide_three, expected_costs
from app.explainer import summarize
from app.recording import finish, new_run
from app.schemas import Decision, History
from fraud_detection.config import load_config

TOTAL = 480
RUN = Path("/workspace/run")
# Counts from a hypothetical population in $50 bins, ending at $250+.
REFERENCE = [330, 275, 185, 115, 60, 35]


class DemoScorer:
    """Transparent additive example. Neither the weights nor the sigmoid are fitted."""

    def __init__(self):
        config = load_config()
        self.policy = config["cost_matrix"], config["step_up"]

    def score(self, raw, history, *, timings=None):
        start = perf_counter_ns()
        amount = raw["TransactionAmt"]
        effects = {
            "TransactionAmt": 2.5 if amount >= 180 else 0,
            "DeviceType": 2.2 if raw.get("DeviceType") == "mobile" else 0,
            "ProductCD": 3.5 if raw.get("ProductCD", "").partition("-")[0] == "R" else 0,
        }
        terms = [*effects.values(), -6.1]
        margin = math.fsum(terms)
        p = 1 / (1 + math.exp(-margin))
        before = perf_counter_ns()
        explanation = summarize(tuple(effects), np.array(terms), margin)
        after = perf_counter_ns()
        result = Decision(
            TransactionID=raw["TransactionID"],
            raw_probability=p,
            fraud_probability=p,
            action=decide_three(p, amount, *self.policy),
            expected_costs_usd=expected_costs(p, amount, *self.policy),
            history=History(**{k: history[k] for k in History.model_fields}),
            explanation=explanation,
        )
        if timings is not None:
            timings.update(
                model_wait_ms=0.0,
                reasons_ms=(after - before) / 1e6,
                scoring_ms=(perf_counter_ns() - after + before - start) / 1e6,
            )
        return result


def transactions(batch):
    """Isolate keys across replays while keeping all 480 scenarios reproducible."""
    rng = random.Random(42)
    for i in range(1, TOTAL + 1):
        card = i % 80
        example = i in (1, TOTAL)
        yield {
            "TransactionID": batch * 1000 + i,
            "TransactionDT": 1_000_000 + 5 * i,
            "TransactionAmt": 250.0 if example else rng.randint(20, 1200) / 4,
            "ProductCD": ("R" if example or rng.random() < 0.16 else "W") + f"-{batch}",
            "DeviceType": "mobile" if example or rng.random() < 0.35 else "desktop",
            "DeviceInfo": f"demo-{batch}-{card}",
            "card1": 1000 + card,
            "addr1": batch % (2**21),
            "D1": batch // (2**21),
        }


def post(client, raw):
    client.request("POST", "/score", json.dumps(raw), {"Content-Type": "application/json"})
    response = client.getresponse()
    body = response.read()
    if response.status != 200:
        raise RuntimeError(f"Simulator stopped at HTTP {response.status}")
    result = Decision.model_validate_json(body)
    if result.TransactionID != raw["TransactionID"]:
        raise ValueError("Unexpected transaction ID")
    return result


def record(folder, client=None):
    path = new_run(folder, TOTAL, REFERENCE)
    try:
        # In this fixed stream each card has one UID and all events fit in one hour.
        counts = Counter()
        scorer = DemoScorer() if client is None else None
        with closing(sqlite3.connect(path)) as db:
            for seq, raw in enumerate(transactions(secrets.randbits(42)), 1):
                prior = counts[raw["card1"]]
                if client is None:
                    decision = scorer.score(
                        raw,
                        dict(is_missing_uid=False, is_new_uid=prior == 0, uid_txn_count_1h=prior),
                    )
                else:
                    decision = post(client, raw)
                if decision.history.uid_txn_count_1h != prior:
                    raise ValueError("Synthetic history mismatch")
                counts[raw["card1"]] += 1
                db.execute(
                    "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        seq,
                        decision.TransactionID,
                        raw["TransactionDT"],
                        raw["TransactionAmt"],
                        decision.raw_probability,
                        decision.fraud_probability,
                        decision.action,
                        prior,
                        min(5, int(raw["TransactionAmt"] // 50)),
                        decision.explanation.model_dump_json()
                        if decision.action == "BLOCK"
                        else None,
                    ),
                )
                if seq % 20 == 0:
                    db.commit()
            db.commit()
    except Exception:
        finish(path, "failed")
        raise
    finish(path, "complete")
    print(f"Recorded {TOTAL} synthetic decisions.")
    return path


def main():
    if sys.argv[1:] == ["simulate"]:
        with closing(HTTPConnection("api", 8000, timeout=20)) as client:
            record(RUN, client)
        return
    if sys.argv[1:] == ["space"]:
        record(RUN)
    elif sys.argv[1:] != ["dashboard"]:
        raise SystemExit("Expected simulate, dashboard or space")
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/dashboard.py",
            "--server.address=0.0.0.0",
            "--server.port=7860",
            "--",
            "--report-dir",
            str(RUN),
        ],
    )


if __name__ == "__main__":
    main()
