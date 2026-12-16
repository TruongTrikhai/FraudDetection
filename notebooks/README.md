# Running the private Kaggle workflow

[Project](../README.md) · [Competition data](https://www.kaggle.com/competitions/ieee-fraud-detection/data) · [Project notebook](https://www.kaggle.com/code/poleyboo/frauddetection)

1. Use an account with competition access. Keep the notebook and its outputs private. Add the competition through **Add Data** and enable Internet for the pinned code and dependencies.
2. Confirm that the notebook's `INPUT` folder contains `train_transaction.csv` and `train_identity.csv`. The chronological holdout comes from labeled training transactions. Kaggle submission data is outside this study.
3. Select a T4 GPU for training, tuning and calibration. Use **Save Version → Save & Run All**. The published experiments use pinned source revisions. Check each notebook's revision before comparing runs.
4. Save output versions separately. Preserve the manifest, SHA-256 files and environment lock. Keep raw inputs, scores, model files, categorical mappings and row-level outputs outside Git and the public Space.

## Notebook order

| Day | Notebook | Purpose |
| ---: | --- | --- |
| 1 | [00_setup.ipynb](00_setup.ipynb) | Project setup and ingestion |
| 2 | [01_eda_oot_split.ipynb](01_eda_oot_split.ipynb) | Chronological split and data quality |
| 3 | [02_uid_quality.ipynb](02_uid_quality.ipynb) | UID coverage and reliability |
| 4 | [03_baselines.ipynb](03_baselines.ipynb) | Baseline classifiers and metrics |
| 5 | [04_threshold_bootstrap.ipynb](04_threshold_bootstrap.ipynb) | Threshold search and block bootstrap |
| 6 | [05_velocity.ipynb](05_velocity.ipynb) | Velocity and elapsed time |
| 7 | [06_deviation_context.ipynb](06_deviation_context.ipynb) | Amount deviations and transaction context |
| 8 | [07_ablation.ipynb](07_ablation.ipynb) | Leakage checks and feature ablation |
| 9 | [08_tuning.ipynb](08_tuning.ipynb) | GPU tuning with temporal validation |
| 10 | [09_calibration.ipynb](09_calibration.ipynb) | Probability calibration |
| 11 | [10_decision_engine.ipynb](10_decision_engine.ipynb) | Amount-dependent decisions |
| 12 | [11_sensitivity.ipynb](11_sensitivity.ipynb) | Verification and sensitivity |
| 13 | [12_final_evaluation.ipynb](12_final_evaluation.ipynb) | Frozen out-of-time evaluation |

Days 1–9 start from the two training CSVs. For Days 10–12, attach the frozen private LightGBM scores from version 14. The published calibration used version 16. The [detailed original runbook](guide.vi.md) records private output names, historical commits and version-specific verification commands.

## Reproduce the published comparison

The final notebook selects the commit with the published aggregate results. The default `uv run --locked make reproduce` path rebuilds the report and chart without accessing Test labels or fitting any model. To check an original version 21 output folder, keep it intact and run the following from the repository root.

```sh
uv run --locked python -X utf8 -m app.day13 --verify-only --report-dir artifacts/kaggle/output-v21
```

Read [Day 13](../reports/day-13/README.md) for the locked protocol. The [Docker demo](../reports/day-22/README.md) needs no Kaggle access.
