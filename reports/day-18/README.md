# Day 18 · Latency and decision logging

[Project](../../README.md) · [Original technical notes in Vietnamese](details.vi.md)

On Windows 11 with a Core i5-12500H and Redis in Docker Desktop, Locust measured 2,000 requests with one virtual user and 8,000 with four, excluding warm-up. At four users, p95 was 26.75 ms with 184.31 requests per second and zero HTTP failures. SHAP and background logging were enabled. The in-memory queue can lose writes during a hard stop. See [benchmark details](benchmark.json). Use the `benchmark` dependency group for this run.

## Reproduction

Use the [private setup](../../README.md#private-research-mode) and the original inputs. Run from the repository root.

```sh
docker compose up -d --wait redis
uv run --locked --group benchmark make reproduce-day18
```
