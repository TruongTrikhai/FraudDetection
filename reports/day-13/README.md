# Day 13 · Frozen out-of-time evaluation

[Project](../../README.md) · [Notebook](../../notebooks/12_final_evaluation.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

Kaggle version 21 scored the latest 118,108 labeled payments once. Every policy saw the same events and cost assumptions. B2 used the threshold optimized on Calibration. M3 saved $20,795.82 (4.75%) against B2. Adding simulated verification raised the total estimated saving to $162,636.81 (37.15%). M3 versus M2 remained inconclusive. See [locked aggregates](metrics.json), [original tables](results.md) and the [comparison plot](ablation.png). Rebuild the report from saved totals with `uv run --locked make reproduce`. This command does not train or reopen Test.
