# Model card · IEEE-CIS fraud risk and M4 decisions

[Evaluation protocol](reports/day-13/README.md) · [Frozen metrics and file hashes](reports/day-13/metrics.json) · [Cost assumptions](config.yaml)

## Intended use

This research model estimates fraud risk for IEEE-CIS-style card transactions. The M4 policy uses that estimate and the transaction amount to compare approval, verification and blocking. The intended users are engineers and analysts studying threshold choice, operating cost and replay. Do not use the demo to make live payment or customer eligibility decisions.

## Model and data

- **Research scorer.** Unweighted LightGBM trial 15 from Kaggle version 14 uses 432 raw features, a training-set categorical encoder and version 16 Platt scaling. The API checks artifact hashes. Redis history is reported separately. Explanations rank positive contributions to the raw log-odds.
- **Data.** A left join on `TransactionID` retained 590,540 labeled IEEE-CIS payments. The chronological 70/10/20 split kept timestamp ties together. Tuning used temporal folds inside Train. Calibration determined thresholds and the calibration method before Test.
- **Public demonstration.** Generated payments and fixed illustrative weights exercise the decision policy. The public Space contains no trained model, customer records or competition inputs.

## Evidence and assumptions

On 118,108 held-out payments, tuned LightGBM reached 0.509266 PR-AUC and 42.08% recall at FPR ≤ 1%. Platt preserved ranking but increased Test Brier loss from 0.022758 to 0.023089. Calibration performance should be monitored separately from ranking.

A missed fraud costs its full amount. A false block costs $5 plus 15% of the amount. Compared with threshold-optimized LightGBM, the two-action M3 policy reduced modeled loss by 4.75%. The M4 estimate of 37.15% assumes a $1 verification fee, 70% fraud prevention and 5% genuine abandonment. IEEE-CIS records no such intervention outcomes. The [paired intervals](README.md#out-of-time-results) describe variation across days under fixed assumptions.

## Risks and controls

False blocks can exclude genuine customers. Missed fraud causes loss. Anonymous inputs and a proxy UID complicate explanations and subgroup analysis. No demographic fairness or causal intervention study was performed. The development stream exhibited input drift, and a 30-day feedback delay limits early diagnosis.

Before any live use, measure local costs and verification outcomes, review subgroup impact, validate probability calibration on recent mature labels, and set review capacity and rollback criteria. Protect transaction logs, restrict access and reconcile failures after Redis writes. Monitor distribution changes, delayed performance and action rates separately.
