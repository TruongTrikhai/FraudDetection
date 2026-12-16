# Day 20 · Delayed labels

[Project](../../README.md) · [Original technical notes in Vietnamese](details.vi.md)

The monitor admits a label only when its payment is at least 30 simulated days old. At the end of Calibration all 59,054 outcomes were pending. Once two full weeks matured, raw LightGBM PR-AUC fell from 0.7007 to 0.5921. The 95% interval for the ECE10 change ran from −0.004169 to +0.003126. The available evidence does not date a deterioration in calibration. See the [performance chart](performance.png) and [daily and weekly metrics](metrics.json).

## Reproduction

Use the [private setup](../../README.md#private-research-mode) and the original inputs. Run from the repository root.

```sh
uv run --locked make reproduce-day20
```
