# Cost-sensitive fraud detection

[![Python CI](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml)
[![Open the synthetic demo](https://img.shields.io/badge/Live_demo-Hugging_Face-08776b)](https://huggingface.co/spaces/pekaboo2401/fraud-detection-demo)

A fraud score leaves an operational question open. Should we approve the payment, request verification, or block it? This project compares those decisions on the last **118,108 labeled IEEE-CIS transactions** in time order.

With approval and blocking alone, the amount-dependent policy reduced modeled loss by **$20,795.82 (4.75%)** against a LightGBM baseline whose threshold was already optimized. Adding simulated verification raised the estimated saving to **$162,636.81 (37.15%)**. Verification outcomes are unavailable in IEEE-CIS, so the larger figure depends on assumptions about intervention and customer behavior.

[Open the interactive demo](https://huggingface.co/spaces/pekaboo2401/fraud-detection-demo) · [Watch the 3-minute walkthrough](reports/day-24/demo.mp4) · [Read the model card](MODEL_CARD.md) · [Inspect the frozen results](reports/day-13/metrics.json) · [Browse daily reports](#daily-reports)

## Try the application

The [public Space](https://huggingface.co/spaces/pekaboo2401/fraud-detection-demo) runs entirely in your browser. The local Docker version also exercises FastAPI, Redis and the simulator. Both use the same 480 generated payments, illustrative score weights and M4 decision rule. The private research workflow uses LightGBM and Platt scaling.

```sh
git clone https://github.com/TruongTrikhai/FraudDetection.git
cd FraudDetection
docker compose up -d
```

Open [Streamlit](http://127.0.0.1:8502) or [API docs](http://127.0.0.1:8000/docs). The simulator exits successfully after sending 480 requests. Choose **Latest** and **Explanation** to see why payment #480 was blocked. In **Cost matrix**, reduce verification effectiveness to zero. All 193 verification decisions change. **Reset to M4 defaults** restores the original scenario.

[![English Streamlit dashboard showing a synthetic $250 payment and the three factors raising its score](reports/day-22/docker.png)](https://huggingface.co/spaces/pekaboo2401/fraud-detection-demo)

Use `docker compose logs simulator` to check completion and `docker compose down` to stop the stack. [Day 22](reports/day-22/README.md) covers isolated ports, dependencies, the clean-clone test and public deployment.

## Evaluation design

- **Data.** [IEEE-CIS](https://www.kaggle.com/competitions/ieee-fraud-detection/data) provides labeled training transactions and a partial identity table. A left join preserved 590,540 payments. The split used transaction time and ID, keeping events in the same second together. The holdout comes from the labeled data. Kaggle leaderboard rows played no part.
- **Time order.** The first 413,378 payments trained the models. The next 59,054 supported calibration and policy selection. The final 118,108 contained 4,064 frauds (3.44%). We saved actions before joining labels for a single evaluation in Kaggle version 21.
- **Selection.** Temporal validation inside Train compared 60 GPU trials. The selected LightGBM uses 432 raw inputs. On Calibration, adding the three historical feature groups individually increased cost. Redis still supplies history for inspection. It has no effect on this model's risk score.
- **Thresholds.** B2 and M1 used the full Calibration window. M2 kept the threshold from the first 23,621 Calibration payments. The remaining 35,433 supported forward comparisons. Platt was selected on Calibration, so development results are exploratory. All policies were frozen before Test.
- **Uncertainty.** Each of 5,000 bootstrap draws resampled the same 24-hour blocks for both members of a comparison. There were 42 blocks, including a partial last block. These intervals condition on fitted models and assumed costs. They exclude uncertainty in real verification outcomes and future distribution shifts.

## Out-of-time results

All amounts are USD. Positive differences mean lower cost than B2. The same events, amounts, labels and error costs apply across rows.

| ID | Policy | Cost | 95% interval for cost | B2 minus cost | Paired 95% interval for difference |
| --- | --- | ---: | ---: | ---: | ---: |
| B0 | XGBoost, 0.5 | 465,255.10 | 414,364.21 to 519,333.42 | -27,498.08 | -59,123.05 to 1,725.54 |
| B1 | LightGBM, 0.5 | 475,688.57 | 422,959.13 to 530,741.13 | -37,931.55 | -72,270.65 to -6,586.87 |
| B2 | LightGBM, 0.12451 | 437,757.02 | 403,221.76 to 473,182.66 | 0.00 | 0.00 to 0.00 |
| M0 | Tuned LightGBM, 0.5 | 480,400.32 | 430,966.01 to 532,276.44 | -42,643.30 | -73,795.11 to -12,576.48 |
| M1 | M0, 0.09126 | 445,153.38 | 412,669.55 to 479,500.89 | -7,396.36 | -21,733.17 to 8,399.44 |
| M2 | Platt, 0.16270 | 417,674.28 | 380,951.05 to 457,087.45 | +20,082.74 | 5,302.60 to 34,065.00 |
| M3 | Platt, amount-dependent | 416,961.20 | 382,972.87 to 452,780.16 | +20,795.82 | 9,362.66 to 32,105.32 |
| M4 | Platt, simulated verification | **275,120.21** | 254,949.96 to 296,114.28 | **+162,636.81** | **142,526.60 to 183,373.93** |

**Why B2 has two different intervals.** B2's total cost varies across resampled days. For the paired difference, every draw subtracts the same B2 total from itself. Both endpoints are therefore zero.

**What changed.** M3 blocked 1,114 fewer genuine payments and approved 149 more fraudulent payments than B2. Against M2 alone, M3 saved $713.08 with a 95% interval from −$9,787.41 to $13,029.69. The data cannot establish a consistent advantage for the dynamic threshold over calibrated fixed decisions.

**What verification adds.** The M3-to-M4 change accounts for $141,840.99 of the estimated saving. Verification was requested on 17,629 payments (14.93%), comprising 1,475 fraudulent and 16,154 genuine payments. The loss calculation uses observed labels and simulated conditional costs for these events. No verification success was observed.

<details>
<summary>Action counts and M4 cost breakdown</summary>

| ID | Approved | Sent to verification | Blocked | Fraud approved | Genuine blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 116,028 | 0 | 2,080 | 2,697 | 713 |
| B1 | 116,208 | 0 | 1,900 | 2,722 | 558 |
| B2 | 112,030 | 0 | 6,078 | 1,844 | 3,858 |
| M0 | 116,349 | 0 | 1,759 | 2,729 | 424 |
| M1 | 110,242 | 0 | 7,866 | 1,564 | 5,366 |
| M2 | 112,892 | 0 | 5,216 | 1,917 | 3,069 |
| M3 | 113,293 | 0 | 4,815 | 1,993 | 2,744 |
| M4 | 97,913 | 17,629 | 2,566 | 965 | 942 |

M4's $275,120.21 includes $88,116.60 of directly missed fraud, $38,042.75 of false blocks, $17,629.00 of verification fees, $92,587.08 of residual fraud after verification and $38,744.78 of modeled abandonment loss.

</details>

### Score quality

| Score | PR-AUC | Average precision | Brier loss | Recall at FPR ≤ 1% | Achieved FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.461342 | 0.461409 | 0.024676 | 38.48% | 0.9961% |
| LightGBM | 0.495468 | 0.495516 | 0.023262 | 41.66% | 0.9952% |
| Tuned LightGBM | 0.509266 | 0.509308 | 0.022758 | 42.08% | 0.9996% |
| Platt | 0.509266 | 0.509308 | 0.023089 | 42.08% | 0.9996% |

PR-AUC uses trapezoidal integration. Recall at the FPR cap describes the ROC curve. The cost table uses the preselected rules. Platt preserved ranking but worsened holdout Brier loss from 0.022758 to 0.023089.

[Day 13 protocol](reports/day-13/README.md) · [Original results and intervals](reports/day-13/results.md) · [Ablation chart](reports/day-13/ablation.png) · [Sensitivity analysis](reports/day-12/README.md)

## How the decision works

For amount `A`, estimated risk `p` and false-block loss `F = 5 + 0.15 × A`, the [decision engine](app/decision_engine.py) compares the following expected costs under the [base assumptions](config.yaml).

| Action | Expected cost in USD |
| --- | --- |
| Approve | `p × A` |
| Block | `(1 − p) × F` |
| Request verification | `1 + 0.30 × p × A + 0.05 × (1 − p) × F` |

M3 blocks at or above `F / (A + F)`. M4 requests verification only if it strictly improves on both direct choices. The $1 fee, 70% fraud interception and 5% genuine abandonment are scenario inputs. In the [27-case development grid](reports/sensitivity.md), recomputing actions saved $13,420.58–$73,207.03 versus M3. Holding actions fixed and varying one input, the advantage disappears at approximately 29.89% fraud interception, 26.21% abandonment or $10.81 per check.

## Serving and monitoring

```text
Simulator → POST /score → input validation → Redis history → risk score → M4 costs
                                                                     ↓
        Streamlit ← SQLite replay ← simulator response        decision log → Parquet
```

The private and local demo APIs reject extra fields, duplicates and out-of-order events. A Redis write can succeed before scoring fails. Investigate that event before retrying. The [offline and online comparison](reports/day-15/parity.json) found zero maximum absolute difference across 58 features on 413,378 Train payments. The [API check](reports/day-16/api.json) matched 256/256 Calibration actions. The [explanation check](reports/day-17/reasons.json) verified 768 positive reasons and reconstructed raw margins on 59,054 payments.

**Local benchmark.** Locust exercised the private API on Windows 11, Core i5-12500H, with Redis in Docker Desktop, SHAP and background logging enabled. Timings exclude warm-up.

| Concurrent users | Requests | p50 | p95 | p99 | Requests/s | HTTP failures |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,000 | 9.87 ms | 13.14 ms | 16.21 ms | 96.37 | 0 |
| 4 | 8,000 | 20.94 ms | 26.75 ms | 34.50 ms | 184.31 | 0 |

[Benchmark configuration](reports/day-18/benchmark.json) · [Drift report](reports/day-19/drift.html) · [Delayed-label performance](reports/day-20/performance.png)

## Limitations

- **Distribution shift.** On Calibration, 25 of 431 inputs crossed PSI 0.2 at least once. `id_13`, `id_31`, `M1`, `M2` and `M3` crossed it in all three periods. A feature alert alone does not establish model decay.
- **Delayed feedback.** With a simulated 30-day delay, all Calibration labels were pending at its end. Once two complete weeks matured, raw PR-AUC fell from 0.7007 to 0.5921. The ECE10 change interval [−0.004169, +0.003126] includes zero. The original selection exercise assumed earlier labels were available.
- **Identity.** The proxy `card1 | addr1 | (day − D1)` covers 88.45% of Train and Calibration. Among recurring keys, 3.96% have conflicting attributes. Actual false matches cannot be measured without verified IDs.
- **External validity.** Results cover one chronological holdout and assumed business costs. Verification needs measured completion, fraud recovery, abandonment and capacity data. We have no subgroup fairness audit or live intervention trial.
- **Operations.** The local benchmark gives no production SLA. The asynchronous logger can lose buffered records on a crash. This demonstration has no live authentication, durable recovery or production access controls.

## Reproduction and tests

Use Python 3.12, uv and Docker Compose. The following checks use synthetic inputs. The last command rebuilds the Day 13 report and chart from saved aggregates without training or reading Test labels.

```sh
uv sync --locked --group dashboard
docker compose up -d --wait redis
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --group dashboard pytest -q
uv run --project monitoring --locked python -m pytest -c monitoring/pyproject.toml monitoring/tests
uv run --locked make reproduce
```

On Windows with MinGW, substitute `mingw32-make` for `make`. Set `FRAUD_REDIS_REQUIRED=1` to fail if integration checks cannot reach Redis. CI also runs the packaged demo on a clean Linux runner.

### Private research mode

Follow the [Kaggle guide](notebooks/README.md) for competition access and GPU training. Keep data and artifacts private. Place the version 21 `lightgbm.txt`, `encoder.json`, `calibrator.json` and `config.yaml` under `artifacts/kaggle/output-v21/`. The native API checks their SHA-256 values against the locked manifest. Stop the Docker demo API before reusing port 8000.

```sh
docker compose stop dashboard simulator api
docker compose up -d --wait redis
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Leave `FRAUD_DEMO` unset for research. The native server returns raw and Platt probabilities, costs, UID history and the largest positive log-odds contributions. With `data/interim/merged.parquet`, the private model files and version 21 `actions.parquet` in the model directory, `make reproduce-day21` replays the saved actions without labels. Run `make dashboard` to open [the private viewer](http://127.0.0.1:8501). All 118,108 decisions across 462 requests matched the frozen recording.

## Interview materials

The [interview guide](reports/day-24/README.md) includes a CV bullet, eight questions with evidence-based answers, a timed walkthrough and [English captions](reports/day-24/demo.en.srt).

## Daily reports

Each English summary links to its supporting material. Days 1–21 retain the original Vietnamese technical notes.

| Day | Report | Day | Report |
| ---: | --- | ---: | --- |
| 1 | [Project setup and ingestion](reports/day-01/README.md) | 13 | [Frozen out-of-time evaluation](reports/day-13/README.md) |
| 2 | [Chronological split and data quality](reports/day-02/README.md) | 14 | [Redis feature store](reports/day-14/README.md) |
| 3 | [UID coverage and reliability](reports/day-03/README.md) | 15 | [Offline and online parity](reports/day-15/README.md) |
| 4 | [Baseline classifiers and metrics](reports/day-04/README.md) | 16 | [Scoring API](reports/day-16/README.md) |
| 5 | [Threshold search and block bootstrap](reports/day-05/README.md) | 17 | [Local score explanations](reports/day-17/README.md) |
| 6 | [Velocity and elapsed time](reports/day-06/README.md) | 18 | [Latency and decision logging](reports/day-18/README.md) |
| 7 | [Amount deviations and transaction context](reports/day-07/README.md) | 19 | [Feature drift](reports/day-19/README.md) |
| 8 | [Leakage checks and feature ablation](reports/day-08/README.md) | 20 | [Delayed labels](reports/day-20/README.md) |
| 9 | [GPU tuning with temporal validation](reports/day-09/README.md) | 21 | [Private replay and Streamlit dashboard](reports/day-21/README.md) |
| 10 | [Probability calibration](reports/day-10/README.md) | 22 | [Packaging and public demo](reports/day-22/README.md) |
| 11 | [Amount-dependent decisions](reports/day-11/README.md) | 23 | [Documentation and release](reports/day-23/README.md) |
| 12 | [Verification and sensitivity](reports/day-12/README.md) | 24 | [Interview and demo](reports/day-24/README.md) |
