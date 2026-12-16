# Day 8 · Leakage checks and feature ablation

[Project](../../README.md) · [Notebook](../../notebooks/07_ablation.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

Perturbing later inputs and shuffling rows left training histories unchanged. On Calibration, the raw-column B2 reference cost $186,574.40. Adding velocity, amount deviations or context separately increased loss by $6,301.45, $1,289.11 and $3,327.58 respectively. Each reduced false blocks while missing more fraud. We kept the raw-column model. This comparison covers the tested groups and settings only.

## Reproduction

Follow the [Kaggle setup](../../notebooks/README.md) for the inputs and device. Run from the repository root.

```sh
uv run --locked make reproduce-day08
```
