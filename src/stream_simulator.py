"""Send the frozen Test stream to a private local API, in (TransactionDT, TransactionID) order."""

import argparse
import json
import sqlite3
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import polars as pl

from app.day14 import temporary_store
from app.day18 import serve
from app.feature_store import connect
from app.main import create_app
from app.replay import (
    ACTIONS,
    BATCH,
    WIRE,
    attach_replay,
    blocked_shap,
    finish,
    load_stream,
    new_run,
)
from app.scoring import artifact_dir


def send(stream, connection, batch_size, rate):
    """Use a single connection. Advance only after an exact acknowledgement."""
    if not 1 <= batch_size <= BATCH or rate < 0 or not np.isfinite(rate):
        raise ValueError("Invalid batch size or playback rate")
    position = 0
    started = monotonic()
    # Serialize the exact stored Float32 amount as a JSON double for the API.
    events = stream.select(WIRE).with_columns(pl.col("TransactionAmt").cast(pl.Float64))
    for i, batch in enumerate(events.iter_slices(batch_size), 1):
        if rate:
            sleep(max(0, started + position / rate - monotonic()))
        connection.request(
            "POST", "/replay", batch.write_json().encode(), {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"Replay stopped at {position}, HTTP {response.status}")
        position += len(batch)
        if json.loads(body) != {"accepted": len(batch), "position": position}:
            raise RuntimeError("Unexpected acknowledgement. Do not retry this run.")
        if i % 50 == 0 or position == len(stream):
            print(f"{position:,} / {len(stream):,} events", flush=True)
    return i


def reconcile(stream, path):
    """Match every recorded event to the frozen stream before marking the run complete."""
    with closing(sqlite3.connect(path)) as db:
        actual = db.execute(
            "SELECT seq, second, id, amount, raw, probability, action, bucket, "
            "explanation IS NOT NULL FROM events ORDER BY seq"
        )
        expected = stream.select(*WIRE, "tuned", "platt", "M4", "bucket")
        for i, (row, ref) in enumerate(zip(actual, expected.iter_rows(), strict=True), 1):
            if row != (i, *ref, int(ref[-2] == "BLOCK")):
                raise ValueError(f"Decision log mismatch at position {i}")
    return {action: int((stream["M4"] == action).sum()) for action in ACTIONS}


def replay(data_dir, directory, folder, limit=None, batch_size=BATCH, rate=0.0):
    stream, reference = load_stream(data_dir, directory, limit)
    print(f"Verified {len(stream):,} frozen events", flush=True)
    path = new_run(folder, len(stream), reference)
    try:
        with connect() as client, temporary_store(client) as store:
            api = create_app(directory=directory, store=store, log_dir=folder / "log")
            explanations = {}
            attach_replay(api, stream, explanations, path)
            with serve(api) as port:
                explanations.update(
                    blocked_shap(stream, data_dir, directory, api.state.scorer.model)
                )
                print(f"Verified SHAP for {len(explanations):,} blocks", flush=True)
                with closing(HTTPConnection("127.0.0.1", port, timeout=90)) as connection:
                    requests = send(stream, connection, batch_size, rate)
        counts = reconcile(stream, path)
        result = {
            "source": "kaggle_v21_actions",
            "split": "test",
            "rows": len(stream),
            "requests": requests,
            "batch_size": batch_size,
            "actions": counts,
            "blocked_explanations": len(explanations),
            "matched": len(stream),
        }
        (folder / "summary.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        (folder / "README.md").write_text(
            "# Day 21 · Transaction replay\n\n"
            f"The API received {len(stream)} transactions in {requests} requests. "
            f"Matched {counts['APPROVE']} approvals, {counts['STEP_UP']} step-ups and "
            f"{counts['BLOCK']} blocks. Verified {len(explanations)} SHAP explanations. "
            "Replay used no labels and did not rescore Test.\n\n"
            "[Summary](summary.json)\n",
            encoding="utf-8",
            newline="\n",
        )
        finish(path, "complete")
        return result
    except BaseException:
        finish(path, "failed")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--directory", type=Path, default=artifact_dir())
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-21"))
    parser.add_argument("--limit", type=int, help="Optional chronological prefix")
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--rate", type=float, default=0, help="Events per second, 0 = no delay")
    args = parser.parse_args()
    print(
        replay(
            args.data_dir, args.directory, args.report_dir, args.limit, args.batch_size, args.rate
        )
    )


if __name__ == "__main__":
    main()
