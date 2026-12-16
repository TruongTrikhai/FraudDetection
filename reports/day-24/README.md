# Day 24 · Interview and three-minute demo

[Project](../../README.md) · [Interactive demo](https://huggingface.co/spaces/pekaboo2401/fraud-detection-demo) · [Download the three-minute video](demo.mp4) · [English captions](demo.en.srt)

## CV bullet

Built a cost-sensitive LightGBM fraud service with FastAPI and Redis that reduced modeled loss by **4.75% ($20,796)** versus threshold-optimized LightGBM on **118,108 out-of-time payments**, with **26.75 ms p95 latency** in a four-user local benchmark.

Use the two-action figure for the headline. When asked about verification, add that the three-action policy reduced simulated loss by **37.15%** under assumed intervention outcomes. The measured evaluation and the local latency benchmark used different workloads.

## Eight interview questions

### 1. Why use an out-of-time split?

I wanted to estimate how a model trained on earlier payments would behave on later payments. Random splitting can mix recurring entities and future patterns into development. I sorted by transaction time, broke ties by ID and kept all events from the same second together. The latest 20% stayed closed until the final run. One holdout cannot establish stability across seasons.

### 2. Why calibrate a good ranking model?

Expected loss depends on the probability itself. Two scores can rank payments identically while implying different decisions. Platt had the best forward Brier result on Calibration, with only a small improvement. On Test it preserved PR-AUC at 0.509266 and worsened Brier loss from 0.022758 to 0.023089. I would retain a raw-score comparison and monitor calibration as labels mature.

### 3. Why use an amount-dependent threshold?

For amount `A`, approving costs `pA` in expectation and blocking costs `(1 − p)(5 + 0.15A)`. Equating them gives `(5 + 0.15A) / (5 + 1.15A)`. The break-even probability is about 39.39% at $10 and 14.53% at $250. M3 saved 4.75% against B2. Against calibrated fixed-threshold M2 alone the saving was $713.08 and the interval crossed zero. The study cannot isolate a reliable gain from changing the threshold rule alone.

### 4. How trustworthy is the UID?

The proxy combines card, address and an inferred starting day. It covered 88.45% of Train and Calibration. Of recurring keys, 3.96% had inconsistent attributes. We lack verified customer IDs, so that percentage is a warning signal and cannot estimate the false-match rate. Missing keys stay separate. The selected model uses raw columns. It does not depend on these online histories.

### 5. What does the parity test protect against?

I replayed transactions through Redis in time order and compared 58 outputs with the offline Polars implementation. A 1,000-row sample and the full 413,378-row Train history matched, including null positions. Maximum absolute error was zero. This catches different window bounds, same-second leakage and stale counters. It does not establish that a feature improves prediction. I tested the model API separately against 256 saved Calibration actions.

### 6. Where did the verification parameters come from?

They are explicit scenario assumptions. A check costs $1, stops 70% of fraud in the challenged group and causes 5% of genuine customers in that group to abandon. IEEE-CIS provides no verification outcomes. The M3-to-M4 change accounts for $141,840.99 of the projected $162,636.81 saving against B2. I would validate those inputs in a controlled pilot with observed fees, successful fraud prevention, completion and abandonment.

### 7. How robust are the gains when costs change?

In 27 Calibration scenarios, M4 reduced modeled loss against M3 by $13,420.58–$73,207.03 when actions were recomputed. The grid varied false-block costs and prevention rates. Holding original actions fixed and changing one assumption at a time, the gain reverses below about 29.89% prevention, above 26.21% abandonment or above $10.81 per challenge. The paired bootstrap quantifies time-sample variation under fixed inputs. It does not validate the assumptions.

### 8. What remains unresolved?

I have no live verification outcomes, verified identity keys, subgroup fairness evaluation or multi-period production trial. Input drift affected 25 features, and delayed labels make early diagnosis difficult. I would first validate intervention assumptions and queue capacity, then run in shadow mode with mature-label monitoring. The current in-memory logging queue also needs durable recovery and reconciliation before live use.

## Three-minute walkthrough

The [video](demo.mp4) includes English narration and selectable captions. It uses synthetic visuals and a verified API trace from a fresh Docker clone. The browser Space replays derived fields locally. The full HTTP and Redis path runs in Compose.

| Time | Show | What to say or do |
| --- | --- | --- |
| 0:00–0:18 | Transaction feed | Introduce the $250 mobile purchase. Identify the synthetic score and the shared decision engine. |
| 0:18–0:35 | Simulator and API | Follow payment #480 to `POST /score`. Show the amount and timestamp. No fraud label enters the request. |
| 0:35–0:53 | Redis history | Events #80, #160, #240, #320 and #400 have the same key. The API reads five earlier events before recording #480. |
| 0:53–1:11 | Explanation | Start at −6.1. Product group adds 3.5, amount adds 2.5 and device adds 2.2. A sigmoid maps 2.1 to 89.09% illustrative risk. |
| 1:11–1:31 | Decision | Approval costs $222.73, verification $68.05 and blocking $4.64 in expectation. Select `BLOCK`. |
| 1:31–1:49 | Audit trail | The API logs the decision to Parquet. The simulator writes the response to the read-only dashboard's SQLite recording. |
| 1:49–2:07 | Latest | Locate #480 in the feed and check the amount, five prior events and action against the API trace. |
| 2:07–2:25 | Cost matrix | Lower fraud prevention to 0%. All 193 step-ups change. Payment #480 stays blocked. Restore defaults. |
| 2:25–2:42 | Drift | Show the synthetic amount PSI of 0.62625. Explain why a distribution alert alone cannot measure fraud performance. |
| 2:42–3:00 | Research comparison | Close with the 4.75% two-action result and explain the assumptions behind the 37.15% simulation. |

## Verify the walkthrough

Start [the Docker stack](../day-22/README.md) and wait for `Recorded 480 synthetic decisions.` in the simulator log. The following command reads the last event from the local synthetic API log without displaying any identifier.

```sh
docker compose exec -T api python -c "import polars as pl; d = pl.read_parquet('artifacts/decision-log/*.parquet'); print(d.sort('recorded_at').tail(1).select('TransactionAmt','history','fraud_probability','action','expected_costs_usd').to_dicts())"
```

On the isolated run, the log contained 480 entries. The last row had amount 250, prior-hour count 5, probability 0.8909031788043871 and action `BLOCK`. The default browser policy matched all 480 Python actions. The three-minute MP4 uses H.264 video, English synthetic speech and embedded English captions.

[Model card](../../MODEL_CARD.md) · [Frozen comparison](../day-13/metrics.json) · [Sensitivity](../day-12/README.md) · [Parity](../day-15/parity.json) · [Latency](../day-18/benchmark.json)
