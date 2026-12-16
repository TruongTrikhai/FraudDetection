# Day 5 · Threshold search and block bootstrap

[Project](../../README.md) · [Notebook](../../notebooks/04_threshold_bootstrap.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

The first search tested 58,286 candidate decisions on Calibration. Moving B1 from 0.5 to about 0.12127 detected 470 additional frauds at the expense of 1,261 more false blocks. Simulated loss dropped by $52,130.03 (21.84%). Selection and measurement shared the same rows, so this is a development estimate. The later GPU run locked B2 at 0.12451024 for [the final comparison](../day-13/README.md).

## Reproduction

Follow the [Kaggle setup](../../notebooks/README.md) for the inputs and device. Run from the repository root.

```sh
uv run --locked make reproduce-day05
```
