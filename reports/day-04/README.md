# Day 4 · Baseline classifiers and metrics

[Project](../../README.md) · [Notebook](../../notebooks/03_baselines.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

B0 uses XGBoost and B1 uses LightGBM. At a fixed 0.5 threshold on the same 59,054 Calibration payments, B0 caught 838 frauds and B1 caught 798. B1 still cost $3,183.18 less because of the values of the missed payments. The scorer reports trapezoidal PR-AUC, average precision, Brier loss and recall at a 1% false positive rate limit separately from action costs.

## Reproduction

Follow the [Kaggle setup](../../notebooks/README.md) for the inputs and device. Run from the repository root.

```sh
uv run --locked make reproduce-day04
```
