# Day 16 · Scoring API

[Project](../../README.md) · [Original technical notes in Vietnamese](details.vi.md)

Start Redis and load the private version 21 files following the [research setup](../../README.md#private-research-mode). The [API](../../app/main.py) validates raw fields and rejects labels, records prior history, predicts risk and returns expected costs and an M4 action. All 256 initial Calibration decisions matched Kaggle, with 211 approvals, 40 step-ups and five blocks. [Numerical checks](api.json) also covered 432 model inputs. HTTP 409 reports duplicate or late events. A 503 after recording requires reconciliation before any retry.

## Reproduction

Use the [private setup](../../README.md#private-research-mode) and the original inputs. Run from the repository root.

```sh
docker compose up -d --wait redis
uv run --locked make reproduce-day16
```
