# Day 15 · Offline and online parity

[Project](../../README.md) · [Original technical notes in Vietnamese](details.vi.md)

A fixed-seed sample of 1,000 Train events and the entire 413,378-event Train history matched for all 58 features. Checks include keys, null positions and exact integer values, with floating-point differences required to stay below 1e-6. The maximum observed absolute error was zero in both comparisons. See the [parity results](parity.json). Replaying the history in order matters even when comparing only sampled events.

## Reproduction

Use the [private setup](../../README.md#private-research-mode) and the original inputs. Run from the repository root.

```sh
docker compose up -d --wait redis
uv run --locked make reproduce-day15
```
