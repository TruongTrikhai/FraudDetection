# Day 6 · Velocity and elapsed time

[Project](../../README.md) · [Notebook](../../notebooks/05_velocity.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

We generated 18 features for the full 590,540-row stream, using separate histories for proxy UID and device strings. Counts, sums and gaps use only events strictly before the query second. An event at the lower bound of a window counts, while simultaneous payments cannot see each other. We tested missing identifiers, repeated times and window boundaries. The chronological stream contains no target-derived features.

## Reproduction

Follow the [Kaggle setup](../../notebooks/README.md) for the inputs and device. Run from the repository root.

```sh
uv run --locked make reproduce-day06
```
