# Day 10 · Probability calibration

[Project](../../README.md) · [Notebook](../../notebooks/09_calibration.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

On 35,433 forward-scored Calibration payments, Platt scaling reduced Brier loss by roughly 0.35%. Its uncertainty interval included zero. The uncalibrated model had the lowest ten-bin expected calibration error. We chose Platt by Brier loss and retained the raw score for comparison. The [reliability plot](reliability.png) shows where estimates disagree with observed frequencies. The final Test Brier result later reversed the small improvement.

## Reproduction

Follow the [Kaggle setup](../../notebooks/README.md) for the inputs and device. Run from the repository root.

```sh
uv run --locked make reproduce-day10
```
