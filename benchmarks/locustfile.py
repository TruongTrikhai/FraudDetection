"""Finite Locust workload on a loopback server started by app.day18.

Keep gevent's monkey patching in this child process. Read Calibration rows from
stdin and return client measurements only, without writing raw requests to disk.
"""

import json
import sys
from itertools import count
from time import perf_counter

from gevent.event import Event
from locust import HttpUser, task
from locust.env import Environment
from locust.exception import StopUser


def run(port: int, users: int, warmup: int, stride: int, rows: list[dict]) -> dict:
    lanes = count()
    ready, finished = Event(), Event()
    warmed = completed = 0
    started = ended = 0.0
    measurements = []
    errors = []

    class Replay(HttpUser):
        host = f"http://127.0.0.1:{port}"

        @task
        def replay(self):
            nonlocal warmed, completed, started, ended
            lane = next(lanes)
            self.client.trust_env = False
            try:
                for index, event in enumerate(rows):
                    if index == warmup:
                        warmed += 1
                        if warmed == users:
                            started = perf_counter()
                            ready.set()
                        ready.wait()
                    if errors:
                        break
                    identifier = event["TransactionID"] + lane * stride
                    response = self.client.post(
                        "/score",
                        json={**event, "TransactionID": identifier},
                        name="warmup" if index < warmup else "measured",
                        timeout=15,
                        allow_redirects=False,
                    )
                    if response.status_code != 200:
                        raise RuntimeError(f"Unexpected HTTP status {response.status_code}")
                    decision = response.json()
                    if decision["TransactionID"] != identifier or decision["policy"] != "M4":
                        raise ValueError("Mismatched response")
                    measurements.append(
                        {
                            "TransactionID": identifier,
                            "http_ms": response.request_meta["response_time"],
                            "action": decision["action"],
                            "fraud_probability": decision["fraud_probability"],
                            "raw_probability": decision["raw_probability"],
                            "reason_count": len(decision["explanation"]["reasons"]),
                        }
                    )
            except Exception as exc:
                errors.append(str(exc))
                ready.set()
            finally:
                completed += 1
                if completed == users:
                    ended = perf_counter()
                    finished.set()
            raise StopUser()

    env = Environment(user_classes=[Replay])
    runner = env.create_local_runner()
    try:
        runner.start(users, spawn_rate=users)
        if not finished.wait(timeout=600):
            raise TimeoutError("Locust replay timed out")
        if errors:
            raise RuntimeError(errors[0])
        if runner.stats.total.num_failures or runner.stats.total.num_requests != users * len(rows):
            raise RuntimeError("Incomplete Locust run")
        return {
            "seconds": ended - started,
            "failures": runner.stats.total.num_failures,
            "responses": measurements,
        }
    finally:
        runner.quit()


if __name__ == "__main__":
    result = run(*map(int, sys.argv[1:]), json.loads(sys.stdin.buffer.read()))
    print(json.dumps(result, allow_nan=False))
