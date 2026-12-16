# Day 17 · Local score explanations

[Project](../../README.md) · [Original technical notes in Vietnamese](details.vi.md)

The [explainer](../../app/explainer.py) uses LightGBM contributions on the same 432-column input as prediction. The base value and signed effects reconstructed the raw margin across 59,054 Calibration rows. All 768 positive reasons in 256 API responses matched the expected order and values. Only the three largest positive effects are displayed. The signed remainder preserves additivity. These effects explain model output before Platt scaling and imply no causal relationship. [Verification summary](reasons.json)

## Reproduction

Use the [private setup](../../README.md#private-research-mode) and the original inputs. Run from the repository root.

```sh
docker compose up -d --wait redis
uv run --locked make reproduce-day17
```
