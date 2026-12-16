# Day 23 · Documentation and release

[Project](../../README.md) · [Model card](../../MODEL_CARD.md) · [CI](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml)

## Evidence

The English README reports all eight policies on a common holdout, score quality, action counts, verification assumptions, the measured latency distribution and observed monitoring limits. [The table regression test](../../tests/test_day13.py) checks the English values against the [locked aggregate file](../day-13/metrics.json) and the [original rendered table](../day-13/results.md). It distinguishes the varying B2 cost from its zero paired difference against itself.

The model card records intended use, risks, missing evidence and controls required before a live trial. Each historical daily README now gives an English summary and points to the original technical record in its own folder. The [notebook guide](../../notebooks/README.md) preserves the private workflow and original version references.

## Packaging checks

- The clean local clone of `dd76385` started with `docker compose up -d` and no local Kaggle data. The simulator exited with code zero. Redis, FastAPI and Streamlit passed health checks. A browser replay and the API log both showed 480 synthetic decisions.
- The [public Space](https://huggingface.co/spaces/pekaboo2401/fraud-detection-demo) uses five public files. The [Docker build](../../.dockerignore) excludes local data, model files, caches, reports and secrets.
- Project metadata and the lockfile use version `1.0.0`. The release tag `v1.0` covers the final reviewed tree, including the interview materials. The [workflow](../../.github/workflows/ci.yml) runs formatting, tests, isolated monitoring checks and a four-service smoke test.
- Local validation passed 312 project tests and 14 monitoring tests. The monitoring environment reported 10 dependency deprecation warnings. Rebuilding the aggregate report produced byte-identical metrics and Markdown. The release check reads the simulator's exit code by container ID so it also works when replay finishes before the check starts.

## Reproduce the checks

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
docker compose up -d --wait redis
uv run --locked --group dashboard pytest
uv run --project monitoring --locked python -m pytest -c monitoring/pyproject.toml monitoring/tests
uv run --locked make reproduce
```

The final command renders the archived report from aggregates. It does not fit a classifier or score the holdout again.
