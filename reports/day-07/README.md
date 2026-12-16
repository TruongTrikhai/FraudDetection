# Day 7 · Amount deviations and transaction context

[Project](../../README.md) · [Notebook](../../notebooks/06_deviation_context.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

Forty additional features bring the behavioral set to 58. They cover historical means and maxima, ratios to prior amounts, product context and first-observation indicators. Each event contributes once to the mean, including tied timestamps. A new UID with no history and a missing UID represent different states. The [feature definitions](../../src/fraud_detection/behavior.py) are shared with the online implementation.

## Reproduction

Follow the [Kaggle setup](../../notebooks/README.md) for the inputs and device. Run from the repository root.

```sh
uv run --locked make reproduce-day07
```
