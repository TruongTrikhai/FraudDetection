# Day 2 · Chronological split and data quality

[Project](../../README.md) · [Notebook](../../notebooks/01_eda_oot_split.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

Sorting by `TransactionDT` and `TransactionID` produced 413,378 training rows, 59,054 Calibration rows and 118,108 Test rows. All payments sharing a second stay together. Calibration contains 2,061 frauds. The boundary code reads only keys, so changing labels or shuffling input does not move a boundary. Timestamps use an artificial origin. The final holdout remained reserved for Day 13.

## Reproduction

Follow the [Kaggle setup](../../notebooks/README.md) for the inputs and device. Run from the repository root.

```sh
uv run --locked make reproduce-day02
```
