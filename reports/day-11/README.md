# Day 11 · Amount-dependent decisions

[Project](../../README.md) · [Notebook](../../notebooks/10_decision_engine.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

For a payment of amount `A`, set `F = 5 + 0.15A`. M3 blocks when the probability reaches `F / (A + F)`. M2 keeps a fixed threshold selected on the first 23,621 Calibration rows. Across the following 35,433 rows, M3 cost $1,032.00 less (0.86%). The paired interval included zero. The [decision chart](decisions.png) illustrates the two rules.

## Reproduction

Follow the [Kaggle setup](../../notebooks/README.md) for the inputs and device. Run from the repository root.

```sh
uv run --locked make reproduce-day11
```
