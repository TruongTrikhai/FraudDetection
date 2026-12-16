# Day 14 · Redis feature store

[Project](../../README.md) · [Original technical notes in Vietnamese](details.vi.md)

The [online store](../../app/feature_store.py) uses an atomic Lua operation to read prior activity and record each accepted event. The first 4,096 Train payments matched Polars across all 58 features. Maximum absolute error was zero. Duplicate IDs and out-of-order events fail explicitly. History expiry is an operational risk. The selected risk model consumes raw columns, so correct histories alone cannot demonstrate a scoring improvement.

## Reproduction

Use the [private setup](../../README.md#private-research-mode) and the original inputs. Run from the repository root.

```sh
docker compose up -d --wait redis
uv run --locked make reproduce-day14
```
