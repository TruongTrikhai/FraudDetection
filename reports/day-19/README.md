# Day 19 · Feature drift

[Project](../../README.md) · [Original technical notes in Vietnamese](details.vi.md)

Evidently compared each Calibration week against 413,378 Train events. Of 431 features, 25 crossed PSI 0.2 at least once. The two complete weeks and the final partial week flagged 21, 12 and six features respectively. Five recurred in every period. Missingness and schema changes can move these distributions. These alerts alone do not establish model degradation. Review the [offline report](drift.html) and [weekly measures](drift.json).

## Reproduction

Use the [private setup](../../README.md#private-research-mode) and the original inputs. Run from the repository root.

```sh
uv run --locked make reproduce-day19
```
