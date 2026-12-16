"""Benchmark actual /score requests with Locust and reconcile the decision log."""

import argparse
import json
import platform
import socket
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from uuid import uuid4

import numpy as np
import polars as pl
import uvicorn

from app.day14 import temporary_store
from app.day16 import TOLERANCE, calibration_prefix
from app.decision_log import STAGES
from app.feature_store import connect
from app.main import create_app
from app.scoring import ROOT, artifact_dir

WARMUP = 100
MEASURED = 2000
PROFILES = (1, 4)
LOAD_SCRIPT = ROOT / "benchmarks/locustfile.py"


class Streams:
    """Route each virtual user's chronological copy to its own history on one Redis."""

    def __init__(self, stores, stride):
        self.client = stores[0].client
        self.stores = stores
        self.stride = stride

    def process(self, event, *, timings):
        store = self.stores[event["TransactionID"] // self.stride]
        return store.process(event, timings=timings)


@contextmanager
def serve(api):
    """Use a fresh local port and wait for lifespan teardown to flush all rows."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(api, access_log=False, log_level="warning"))
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = monotonic() + 60
            while not server.started:
                if not worker.is_alive() or monotonic() >= deadline:
                    raise RuntimeError("Benchmark API failed to start")
                sleep(0.05)
            yield port
        finally:
            server.should_exit = True
            worker.join(timeout=60)
            if worker.is_alive():
                raise TimeoutError("Benchmark API did not stop")


def percentiles(values: np.ndarray) -> dict:
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite, non-negative latency samples")
    result = np.percentile(values, [50, 95, 99], method="linear")
    return dict(zip(("p50", "p95", "p99"), result.tolist(), strict=True))


def summarize(responses, logs, expected, users, stride, warmup, seconds):
    """Validate every response and log, then exclude only the predefined warmup."""
    key = "TransactionID"
    reference = pl.concat(
        [
            expected.with_row_index("position").with_columns(pl.col(key) + lane * stride)
            for lane in range(users)
        ]
    ).sort(key)
    responses, logs = responses.sort(key), logs.sort(key)
    ids = reference[key]
    if ids.n_unique() != len(ids) or not ids.equals(responses[key]) or not ids.equals(logs[key]):
        raise ValueError("Missing, duplicate or unrelated transaction IDs")
    if not logs["TransactionDT"].equals(reference["TransactionDT"]):
        raise ValueError("Logged transaction times do not match the replay")
    if not logs["reasons"].list.len().equals(responses["reason_count"]):
        raise ValueError("Reason count mismatch")
    for frame in (responses, logs):
        if not frame["action"].equals(reference["M4"]):
            raise ValueError("Decision differs from Kaggle")
        for field, ref in (("raw_probability", "tuned"), ("fraud_probability", "platt")):
            delta = (frame[field] - reference[ref]).abs().to_numpy()
            if not np.all(delta < TOLERANCE):
                raise ValueError("Probability differs from Kaggle")

    mask = reference["position"] >= warmup
    http = responses["http_ms"].filter(mask).to_numpy()
    stages = logs.filter(mask).select(STAGES)
    if not len(http) or not 0 < seconds < float("inf"):
        raise ValueError("Empty measurement interval")
    if (stages["redis_ms"] > stages["feature_store_ms"]).any():
        raise ValueError("Redis duration exceeds the feature-store window")
    return {
        "users": users,
        "total_requests": len(ids),
        "warmup_requests": len(ids) - len(http),
        "measured_requests": len(http),
        "matched_decisions": logs.height,
        "elapsed_seconds": seconds,
        "requests_per_second": len(http) / seconds,
        "latency_ms": {
            "http_ms": percentiles(http),
            **{name: percentiles(stages[name].to_numpy()) for name in STAGES},
        },
    }


def benchmark(events, expected, users: int, warmup: int, folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=False)
    stride = events["TransactionID"].max() + 1
    with connect() as client, ExitStack() as stack:
        stores = [stack.enter_context(temporary_store(client)) for _ in range(users)]
        api = create_app(store=Streams(stores, stride), log_dir=folder / "log")
        with serve(api) as port:
            proc = subprocess.run(
                [sys.executable, str(LOAD_SCRIPT), str(port), str(users), str(warmup), str(stride)],
                input=events.write_json().encode("utf-8"),
                stdout=subprocess.PIPE,
                check=True,
                timeout=660,
            )
    run = json.loads(proc.stdout)
    responses = pl.DataFrame(run["responses"])
    responses.write_parquet(folder / "client.parquet")
    logs = pl.read_parquet(folder / "log/*.parquet")
    summary = summarize(responses, logs, expected, users, stride, warmup, run["seconds"])
    return {**summary, "http_failures": run["failures"]}


def machine() -> dict:
    import psutil

    processor = platform.processor()
    if sys.platform == "win32":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as cpu:
            processor = winreg.QueryValueEx(cpu, "ProcessorNameString")[0].strip()
    with connect() as client:
        redis_version = client.info("server")["redis_version"]
    return {
        "os": platform.platform(),
        "cpu": processor,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "ram_gib": round(psutil.virtual_memory().total / (1024**3), 2),
        "python": platform.python_version(),
        "redis_server": redis_version,
        **{name: version(name) for name in ("locust", "fastapi", "uvicorn", "lightgbm", "polars")},
    }


def render(result: dict) -> str:
    host = result["machine"]
    lines = [
        "# Day 18 · POST /score latency",
        "",
        f"{host['cpu']}, {host['physical_cores']} cores, {host['logical_cores']} threads, "
        f"RAM {host['ram_gib']} GiB. {host['os']}, Python {host['python']}, "
        f"Locust {host['locust']}, Redis {host['redis_server']}.",
    ]
    for run in result["profiles"]:
        lines += [
            "",
            f"## {run['users']} virtual user(s)",
            "",
            f"Matched {run['matched_decisions']} decisions. "
            f"Excluded {run['warmup_requests']} warm-up requests, "
            f"measured {run['measured_requests']} requests, {run['http_failures']} HTTP errors. "
            f"Throughput was {run['requests_per_second']:.2f} requests per second.",
            "",
            "| Measure (ms) | p50 | p95 | p99 |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name, p in run["latency_ms"].items():
            lines.append(f"| {name} | {p['p50']:.3f} | {p['p95']:.3f} | {p['p99']:.3f} |")
    return "\n".join(lines) + "\n"


def reproduce(data_dir: Path, report_dir: Path):
    events, expected = calibration_prefix(data_dir, artifact_dir(), rows=WARMUP + MEASURED)
    run_dir = report_dir / "runs" / uuid4().hex
    result = {"machine": machine(), "split": "calibration", "profiles": []}
    for users in PROFILES:
        print(f"Locust: {users} users x {len(events)} requests")
        profile = benchmark(events, expected, users, WARMUP, run_dir / f"users-{users}")
        result["profiles"].append(profile)
        print(json.dumps(profile, indent=2))
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    for dest in (run_dir, report_dir):
        (dest / "benchmark.json").write_text(output, encoding="utf-8", newline="\n")
        (dest / "README.md").write_text(render(result), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    reproduce(args.data_dir, args.report_dir)
