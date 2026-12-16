# Day 21 · Private replay and Streamlit dashboard

[Project](../../README.md) · [Original technical notes in Vietnamese](details.vi.md)

The simulator replayed 118,108 frozen decisions in 462 ordered HTTP requests. All actions matched Kaggle, including 97,913 approvals, 17,629 verification requests and 2,566 blocks with SHAP explanations. [Replay counts](summary.json) exclude labels. History starts at the Test boundary and does not feed the selected model. The dashboard reads SQLite in read-only mode. Use **Transaction feed**, **SHAP**, **Cost matrix** and **Drift** to inspect the recording. Sliders never update the stored policy. For a public example, open the [synthetic demo](../day-22/README.md).

## Reproduction

Use the [private setup](../../README.md#private-research-mode) and the original inputs. Run from the repository root.

```sh
docker compose up -d --wait redis
uv run --locked make reproduce-day21
make dashboard
```
