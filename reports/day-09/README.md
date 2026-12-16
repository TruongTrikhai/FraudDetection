# Day 9 · GPU tuning with temporal validation

[Project](../../README.md) · [Notebook](../../notebooks/08_tuning.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

Optuna ran 60 trials on a Kaggle T4. Unweighted LightGBM trial 15 from version 14 reduced temporal validation cost within Train by 3.80% against B2. On Calibration, B2 was cheaper by $795.68. We retained both candidates for the frozen comparison. Model selection, threshold choices and temporal folds all precede the Test evaluation.

## Reproduction

Follow the [Kaggle setup](../../notebooks/README.md) for the inputs and device. Run from the repository root.

```sh
uv run --locked make reproduce-day09 REPORT_DIR=artifacts/day-09-new
```
