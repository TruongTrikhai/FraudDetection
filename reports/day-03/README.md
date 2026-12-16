# Day 3 · UID coverage and reliability

[Project](../../README.md) · [Notebook](../../notebooks/02_uid_quality.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

A row-local key combines `card1`, `addr1` and `floor(TransactionDT / 86400) − D1`. It covers 88.45% of Train and Calibration. Among 69,057 recurring keys, 2,736 (3.96%) have inconsistent card or address attributes. That signals ambiguity. Without verified identities, the actual collision rate remains unknown. Incomplete keys keep null histories so unrelated missing records never share activity.

## Reproduction

Follow the [Kaggle setup](../../notebooks/README.md) for the inputs and device. Run from the repository root.

```sh
uv run --locked make reproduce-day03
```
