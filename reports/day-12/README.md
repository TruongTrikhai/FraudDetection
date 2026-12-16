# Day 12 · Verification and sensitivity

[Project](../../README.md) · [Notebook](../../notebooks/11_sensitivity.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

M4 adds verification only when its expected loss beats both direct actions. The assumed $1 fee, 70% fraud interception rate and 5% genuine abandonment rate led to 12.86% verification and $44,700.70 lower simulated loss than M3 on the 35,433-row development window. All [27 scenarios](../sensitivity.md) favored M4 over M3. With fixed actions and one assumption varied at a time, a fee above roughly $10.81 or interception below 29.89% reverses that result.

## Reproduction

Follow the [Kaggle setup](../../notebooks/README.md) for the inputs and device. Run from the repository root.

```sh
uv run --locked make reproduce-day12
```
