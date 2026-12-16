# Day 1 · Project setup and ingestion

[Project](../../README.md) · [Notebook](../../notebooks/00_setup.ipynb) · [Original technical notes in Vietnamese](details.vi.md)

The ingestion job left-joins the two IEEE-CIS training tables on `TransactionID`. A transaction survives even when no identity record exists. We check key uniqueness, types and row counts before writing the 590,540-row merged Parquet file. The SHA-256 recorded on Kaggle matched the local copy. The [shared configuration](../../config.yaml) freezes the split, random seed and cost settings. Keep the competition inputs and output files private.

Run the synthetic ingestion checks with `uv run --locked pytest -q tests/test_ingest.py`.
