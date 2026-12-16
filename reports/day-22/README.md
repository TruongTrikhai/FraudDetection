# Day 22 · Packaging and public demo

[Project](../../README.md) · [Public Space](https://huggingface.co/spaces/pekaboo2401/fraud-detection-demo) · [Docker preview](docker.png) · [Browser preview](space.png)

## Run the four services

From a fresh checkout with Docker Compose and the Docker engine running, use the following commands.

```sh
git clone https://github.com/TruongTrikhai/FraudDetection.git
cd FraudDetection
docker compose up -d
docker compose ps -a
docker compose logs simulator
```

Open the [dashboard](http://127.0.0.1:8502), [API contract](http://127.0.0.1:8000/docs) or [health check](http://127.0.0.1:8000/health). The first build downloads the base image and [locked packages](../../deploy/requirements.txt). No Kaggle files, Python installation, GPU or credentials are required.

| Service | Responsibility | Expected state after replay |
| --- | --- | --- |
| Redis | Maintains pre-event history in the isolated `fraud:demo` namespace | Healthy |
| FastAPI | Validates requests, scores the illustrative features, applies M4 and logs decisions | Healthy |
| Simulator | Posts one event at a time to `/score`, checks UID counts and publishes a SQLite recording | Exited with code 0 |
| Streamlit | Reads the recording from a read-only volume | Healthy |

The [Compose file](../../docker-compose.yml) binds host ports to loopback. Set `FRAUD_REDIS_PORT`, `FRAUD_API_PORT` or `FRAUD_DASHBOARD_PORT` before starting to avoid a port conflict. A new run isolates its generated IDs. Use `docker compose start simulator` to record another batch. Use `docker compose stop dashboard simulator api` to keep a shared Redis running, or `docker compose down` to stop the complete stack while retaining volumes.

## What the demo measures

The [generator](../../app/demo.py) produces 480 synthetic payments, with 80 recurring keys in a single hour. A fixed intercept of −6.1 and example weights for product group, amount and device produce an illustrative risk. The [decision engine](../../app/decision_engine.py) uses the research cost assumptions. This setup tests the application and arithmetic. It provides no estimate of fraud accuracy.

A fresh local clone of `dd76385` on Docker Desktop used a new project name, separate volumes and alternate ports. It had no virtual environment or private inputs. The API, Redis and dashboard passed their health checks and the simulator exited successfully. The local run produced **231 approvals, 193 step-ups and 56 blocks**. Redis matched the expected prior-hour count on every event. Chrome checks covered all four tabs, playback, and 390 px and desktop layouts. The private viewer on port 8501 still reads the [Day 21 recording](../day-21/summary.json) with its real model contributions. We kept the frozen Test decisions unchanged.

## Public version

The [Space](https://huggingface.co/spaces/pekaboo2401/fraud-detection-demo) runs an interactive static application. The host required a paid plan for server-side Docker. The free version uses five files, including one precomputed synthetic replay. [The publisher](../../deploy/publish.py) builds them directly from the generator and numeric policy settings. It reads no competition records or fitted model files. No API or Redis instance is exposed by the Space.

All 480 browser decisions matched Python at the default settings. With verification effectiveness set to zero, all 193 step-ups changed. Resetting restored the original actions. The amount PSI was 0.62625 against the illustrative reference. That alert has no bearing on the research data.

```sh
uv run --locked --group dashboard pytest -q tests/test_day22.py
uv run --locked python -m deploy.publish --preview artifacts/space-preview
```

Open `artifacts/space-preview/index.html` locally. The optional publishing command is `uv run --locked --with huggingface_hub python -m deploy.publish --owner YOUR_USERNAME`. It requires a logged-in owner and publishes to their public `fraud-detection-demo` Space.

To refresh Docker dependencies after a deliberate lockfile update, run `uv export --locked --only-group demo --no-emit-project --no-hashes --no-annotate --no-header -o deploy/requirements.txt`. The [build allowlist](../../.dockerignore) excludes local inputs, logs, reports and credentials.
