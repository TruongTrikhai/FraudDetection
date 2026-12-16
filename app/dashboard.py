"""Read-only Streamlit viewer for research and synthetic replays."""

import argparse
import json
import os
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from time import monotonic

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.explainer import feature_label
from app.playback import ACTIONS, amount_psi, compare_costs, current_run, snapshot, status
from fraud_detection.config import load_config

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"APPROVE": "#098779", "STEP_UP": "#d59020", "BLOCK": "#d64a60"}
FLOW = "Transaction feed"


DEMO = os.getenv("FRAUD_DEMO") == "1"
RISK_LABEL = "Illustrative risk" if DEMO else "Platt probability"
METHOD = "Weights" if DEMO else "SHAP"
SOURCE = "Synthetic demo · Illustrative scores" if DEMO else "IEEE-CIS · LightGBM + Platt"


def number(value, digits=2):
    return f"{value:,.{digits}f}"


def integer(n):
    return number(n, 0)


def pill(action):
    return f'<span class="pill {action}">{ACTIONS[action]}</span>'


def title(name):
    st.html(f'<div class="section">{name}</div>')


def display_time(second, config):
    origin = datetime.fromisoformat(config["simulated_origin"])
    return (origin + timedelta(seconds=int(second))).strftime("%b %d · %H:%M:%S")


def header(label):
    st.html(f"""
    <div class="shell"><div class="shell-title">
    <div class="logo"></div><div><div class="kicker">{SOURCE}</div>
    <div class="page-title">Transaction monitor</div></div></div>
    <div class="signal">{label}</div></div>""")


def metrics(events, total):
    count = events["action"].value_counts()
    cards = [
        (
            "Processed",
            len(events),
            f"of {integer(total)} transactions",
            "#305f91",
            len(events) / total,
        )
    ]
    for code, label in ACTIONS.items():
        n = count.get(code, 0)
        cards.append(
            (
                label,
                n,
                f"{number(100 * n / len(events))}% of processed transactions",
                COLORS[code],
                n / len(events),
            )
        )
    html = ""
    for name, value, foot, color, ratio in cards:
        html += f"""<div class="stat"><div class="card-top">{name}
        <span class="dot" style="color:{color}"></span></div>
        <div class="stat-value">{integer(value)}</div><div class="stat-foot">{foot}</div>
        <div class="track"><span style="background:{color};width:{100 * ratio}%"></span>
        </div></div>"""
    st.html(f'<div class="cards">{html}</div>')


def explain(seq, event, config):
    data = json.loads(event.explanation)
    reasons = data["reasons"]
    rows = ""
    for reason in reasons:
        size = 100 * reason["contribution"] / reasons[0]["contribution"]
        label = escape(feature_label(reason["feature"]))
        rows += f"""<div class="reason"><div class="rowline"><strong>{label}</strong>
        <b>+{number(reason["contribution"], 3)}</b></div>
        <div class="track"><span style="background:#d64a60;width:{size}%"></span></div></div>"""
    if not rows:
        rows = '<div class="note">No feature raised the score.</div>'
    st.html(f"""<div class="panel"><div class="card-top"><div class="section">
        Transaction #{integer(seq)}</div>{pill("BLOCK")}</div>
        <div class="muted">{display_time(event.second, config)} · Simulated time</div>
        <div class="pairs"><div><div class="muted">{RISK_LABEL}</div>
        <b>{number(event.probability * 100)}%</b></div><div><div class="muted">Amount (USD)</div>
        <b>{number(event.amount)}</b></div></div>
        <div class="kicker">{METHOD} &nbsp; / &nbsp; POSITIVE CONTRIBUTIONS</div>{rows}
        <div class="note">Values are in raw log-odds. Bars are relative to the largest
        positive contribution for this transaction.</div></div>""")


def feed(events, config):
    left, right = st.columns([1.7, 1], gap="medium")
    with left:
        title("Risk by transaction sequence")
        points = events.tail(500).reset_index()[
            ["seq", "probability", "action", "second", "amount"]
        ]
        points["time"] = points["second"].map(lambda s: display_time(s, config))
        points["label"] = points["action"].map(ACTIONS)
        chart = (
            alt.Chart(points)
            .mark_circle(size=44, opacity=0.82)
            .encode(
                x=alt.X(
                    "seq:Q",
                    scale=alt.Scale(zero=False),
                    title=None,
                    axis=alt.Axis(format="d", tickCount=6, grid=False),
                ),
                y=alt.Y(
                    "probability:Q",
                    title=None,
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%", tickCount=5),
                ),
                color=alt.Color(
                    "label:N",
                    scale=alt.Scale(domain=list(ACTIONS.values()), range=list(COLORS.values())),
                    legend=alt.Legend(orient="top", title=None, direction="horizontal"),
                ),
                tooltip=[
                    alt.Tooltip("seq:Q", title="Sequence"),
                    alt.Tooltip("time:N", title="Simulated time"),
                    alt.Tooltip("amount:Q", title="USD", format=".2f"),
                    alt.Tooltip("probability:Q", title="Risk", format=".2%"),
                    alt.Tooltip("label:N", title="Decision"),
                ],
            )
            .properties(height=288)
        )
        st.altair_chart(chart, width="stretch")
        st.caption(f"{len(points)} most recent transactions · {RISK_LABEL} · Simulated time")
    with right:
        blocked = events[events.action == "BLOCK"]
        if len(blocked):
            explain(blocked.index[-1], blocked.iloc[-1], config)
        else:
            st.info("No transactions have been blocked in this segment.")
    col, selector = st.columns([2, 1])
    col.html('<div class="section">Recent transactions</div>')
    choice = selector.selectbox(
        "Filter by decision",
        ["All decisions", *ACTIONS.values()],
        label_visibility="collapsed",
        key="action_filter",
    )
    visible = events if choice == "All decisions" else events[events.action.map(ACTIONS) == choice]
    rows = ""
    for row in visible.tail(20).iloc[::-1].itertuples():
        prior = "—" if pd.isna(row.prior_hour) else integer(row.prior_hour)
        rows += f"""<tr><td>#{integer(row.Index)}</td><td>{display_time(row.second, config)}</td>
        <td>{number(row.amount)}</td><td>{prior}</td><td>{number(row.probability * 100)}%</td>
        <td>{pill(row.action)}</td></tr>"""
    if not rows:
        st.info("No transactions match this filter.")
    else:
        st.html(f"""<div class="panel feed"><table><thead><tr><th>Sequence</th>
        <th>Simulated time</th><th>Amount (USD)</th><th>Prior hour, same UID</th>
        <th>Risk</th><th>Decision</th></tr></thead><tbody>{rows}</tbody></table></div>""")


def shap_view(events, config):
    blocked = events[events.action == "BLOCK"]
    if blocked.empty:
        st.info("Play more transactions to see a blocked payment.")
        return
    title("What raised the risk score?")
    seq = st.selectbox(
        "Blocked transaction · search by sequence",
        blocked.index[::-1].tolist(),
        format_func=lambda n: f"#{n}   ·   {number(blocked.at[n, 'amount'])} USD",
    )
    row = blocked.loc[seq]
    data = json.loads(row.explanation)
    a, b = st.columns([1, 1.3], gap="large")
    with a:
        explain(seq, row, config)
    with b:
        title("From model score to M4 decision")
        entries = [("Base value", data["base_value"])]
        entries.extend((r["feature"], r["contribution"]) for r in data["reasons"])
        entries.extend(
            [
                ("Other contributions", data["other_contribution"]),
                ("Total log-odds", data["raw_score"]),
            ]
        )
        st.html(
            "".join(
                f'<div class="rowline">{escape(name)}<strong>{number(v, 5)}</strong></div>'
                for name, v in entries
            )
        )
        st.write(
            f"Illustrative risk **{number(100 * row.probability)}%**"
            if DEMO
            else f"Raw probability **{number(100 * row.raw)}%** · "
            f"{RISK_LABEL} **{number(100 * row.probability)}%**"
        )
        scenario = compare_costs(events.loc[[seq]], config["cost_matrix"], config["step_up"])
        st.caption("Expected cost per action under the original assumptions (USD)")
        st.html(
            "".join(
                f'<div class="rowline">{pill(code)}<strong>{number(v[0])}</strong></div>'
                for code, v in scenario["costs"].items()
            )
        )
        st.caption(
            "Contributions explain the raw score. M4 also considers the amount and costs. "
            "This view uses no fraud labels."
        )


def reset_costs():
    for key in ("base", "fp", "fn", "fee", "rate", "abandon"):
        st.session_state.pop("cost_" + key, None)


def scenario(events, config):
    title("Explore alternative costs")
    st.caption("Explore this segment without changing recorded scores or decisions.")
    cm, step = config["cost_matrix"].copy(), config["step_up"].copy()
    controls, results = st.columns([1, 1.55], gap="large")
    with controls:
        cm["false_positive_base"] = st.slider(
            "Fixed cost of a false block (USD)",
            0.5,
            30.0,
            cm["false_positive_base"],
            0.5,
            key="cost_base",
        )
        cm["false_positive_amount_rate"] = (
            st.slider(
                "False block loss as a share of amount",
                0,
                100,
                round(cm["false_positive_amount_rate"] * 100),
                format="%d%%",
                key="cost_fp",
            )
            / 100
        )
        cm["false_negative_amount_rate"] = (
            st.slider(
                "Missed fraud loss as a share of amount",
                0,
                200,
                round(cm["false_negative_amount_rate"] * 100),
                format="%d%%",
                key="cost_fn",
            )
            / 100
        )
        step["c_su"] = st.slider(
            "Cost per verification (USD)", 0.0, 10.0, step["c_su"], 0.25, key="cost_fee"
        )
        step["r"] = (
            st.slider(
                "Fraud stopped by verification",
                0,
                100,
                round(step["r"] * 100),
                format="%d%%",
                key="cost_rate",
            )
            / 100
        )
        step["a"] = (
            st.slider(
                "Genuine customers who abandon verification",
                0,
                100,
                round(step["a"] * 100),
                format="%d%%",
                key="cost_abandon",
            )
            / 100
        )
        st.button("Reset to M4 defaults", on_click=reset_costs)
    with results:
        result = compare_costs(events, cm, step)
        st.metric("Decisions changed", integer(result["changed"]))
        table = []
        for code, label in ACTIONS.items():
            old = int((events.action == code).sum())
            new = int((result["actions"] == code).sum())
            table.append({"Decision": label, "Original": old, "Scenario": new, "Change": new - old})
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        x, y = st.columns(2)
        x.metric("Original actions (USD)", number(result["current_cost"]))
        y.metric("Scenario actions (USD)", number(result["scenario_cost"]))
        st.caption(
            "Both totals use the same selected assumptions. "
            "These are expected costs based on probabilities. Actual losses are unknown."
        )
        n = st.number_input(
            "Inspect a transaction by sequence",
            min_value=1,
            max_value=len(events),
            value=len(events),
            step=1,
        )
        chosen = result["actions"][n - 1]
        st.html(
            f'<div class="rowline">Original {pill(events.at[n, "action"])}'
            f" Scenario {pill(chosen)}</div>"
        )
        st.html(
            "".join(
                f'<div class="rowline">{ACTIONS[k]}<strong>{number(v[n - 1])} USD</strong></div>'
                for k, v in result["costs"].items()
            )
        )


@st.cache_data
def drift_archive():
    return json.loads((ROOT / "reports/day-19/drift.json").read_text(encoding="utf-8"))


def drift_view(events, reference):
    archive = {"threshold": 0.2} if DEMO else drift_archive()
    threshold = archive["threshold"]
    psi, p, q = amount_psi(reference, events.bucket.to_numpy())
    title("Transaction amounts · replay vs. reference")
    verdict = "Above threshold" if psi > threshold else "Within threshold"
    a, b = st.columns([1, 3])
    with a:
        st.metric("Amount PSI", number(psi, 5))
        st.write(f"**{verdict}**")
        st.caption(
            f"Alert if PSI > {number(threshold, 1)}. Comparing {integer(len(events))} "
            f"processed transactions with {integer(sum(reference))} reference transactions."
        )
    with b:
        levels = np.flatnonzero(p + q > 0)
        chart = pd.DataFrame(
            {
                "Bin": np.tile(np.arange(1, len(levels) + 1), 2),
                "Share": np.concatenate([p[levels], q[levels]]),
                "Source": np.repeat(["Reference", "Replay"], len(levels)),
            }
        )
        st.altair_chart(
            alt.Chart(chart)
            .mark_bar()
            .encode(
                x=alt.X("Bin:O", title="Amount bins, low to high", axis=alt.Axis(labelAngle=0)),
                xOffset="Source:N",
                y=alt.Y("Share:Q", axis=alt.Axis(format=".0%")),
                color=alt.Color(
                    "Source:N",
                    scale=alt.Scale(domain=["Reference", "Replay"], range=["#89a4ba", "#087a72"]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["Bin:O", "Source:N", alt.Tooltip("Share:Q", format=".2%")],
            )
            .properties(height=245),
            width="stretch",
        )
    if DEMO:
        st.caption(
            "Synthetic reference · USD 50 bins up to 250, then 250+. "
            "Small samples can trigger alerts."
        )
        return
    st.divider()
    title("Day 19 · Calibration vs. Train")
    st.caption(
        "This historical Evidently report is fixed. The amount chart above follows playback."
    )
    labels = [
        f"Week {i + 1}" + (" · partial week" if w["partial"] else "")
        for i, w in enumerate(archive["weeks"])
    ]
    c, d, e = st.columns([1.2, 1.6, 1])
    choice = c.selectbox("Calibration period", labels)
    week = labels.index(choice)
    search = d.text_input("Find feature", placeholder="Try id_13")
    with e:
        st.write("")
        only = st.checkbox("Alerts only", value=True)
    rows = []
    for feature in archive["features"]:
        w = feature["weeks"][week]
        if (only and not w["alert"]) or search.strip().lower() not in feature["name"].lower():
            continue
        rows.append(
            {
                "Feature": feature["name"],
                "PSI": w["psi"],
                "Raw W1": w["wasserstein"],
                "Normalized W1": w["normalized"],
                "Train missing (%)": 100 * feature["train_missing"],
                "Week missing (%)": 100 * w["missing"],
                "Status": "Alert" if w["alert"] else "Within threshold",
            }
        )
    w = archive["weeks"][week]
    st.caption(f"{integer(w['rows'])} transactions · {w['alerts']} alerts · W1 for numbers only")
    if rows:
        table = pd.DataFrame(rows).sort_values("PSI", ascending=False)
        for name in ("Raw W1", "Normalized W1"):
            table[name] = table[name].map(lambda x: "—" if pd.isna(x) else number(x, 5))
        st.dataframe(table, hide_index=True, width="stretch")
    else:
        st.info("No matching features.")


@st.cache_resource(max_entries=2)
def completed(path):
    return snapshot(path)


def main():
    st.set_page_config(page_title="Transaction monitor · IEEE-CIS", layout="wide")
    st.html(ROOT / "app/dashboard.css")
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=Path, default=ROOT / "artifacts/day-21")
    folder = parser.parse_known_args()[0].report_dir
    config = load_config(ROOT / "config.yaml")

    @st.fragment(run_every=2.0)
    def watch_session(previous):
        if (folder / "current.txt").exists() and previous != current_run(folder):
            st.rerun()

    try:
        path = current_run(folder)
    except FileNotFoundError:
        watch_session(None)
        header("Waiting for data")
        st.info(
            "Waiting for the simulator to publish its first recording."
            if DEMO
            else "No recording yet. Run make reproduce-day21 from the project root."
        )
        st.button("Refresh")
        return
    watch_session(path)
    s = st.session_state
    if s.get("source") != path.name:
        s.update(source=path.name, mode="follow", cursor=0)
    active = status(path) == "running" or s.mode == "play"

    @st.fragment(run_every=1.0 if active else None)
    def panel():
        if path != current_run(folder):
            st.rerun()
        data, total, ref, state = completed(path) if status(path) == "complete" else snapshot(path)
        if not len(data):
            header("Waiting for the first batch")
            if state == "failed":
                st.error("Replay stopped after an error. Check the simulator logs.")
            return
        if s.mode == "follow":
            s.cursor = len(data)
        elif s.mode == "play":
            now = monotonic()
            add = int((now - s.tick) * s.get("speed", 100))
            if add:
                s.cursor = min(len(data), s.cursor + add)
                s.tick = now
            if s.cursor == len(data):
                s.mode = "follow"
                st.rerun()
        if state == "failed":
            st.warning("Replay interrupted. Only committed batches are shown.")
        label = {
            "play": "Playing",
            "pause": "Paused",
            "follow": {
                "complete": "Complete",
                "running": "Receiving from API",
                "failed": "Interrupted",
            }[state],
        }[s.mode]
        header("M4 &nbsp; · &nbsp; " + label)
        events = data.iloc[: s.cursor]
        metrics(events, total)
        tabs = st.tabs(
            [FLOW, "Explanation" if DEMO else "SHAP", "Cost matrix", "Drift"],
            key="view",
            on_change="rerun",
        )
        if tabs[0].open:
            with tabs[0]:
                start, reset, end, speed, clock = st.columns(
                    [1.05, 1, 1, 1.25, 2.2], vertical_alignment="center"
                )
                playing = s.mode == "play" or (s.mode == "follow" and state == "running")
                if start.button(
                    "Pause" if playing else "Replay" if s.cursor == len(data) else "Resume",
                    type="primary",
                    width="stretch",
                ):
                    if playing:
                        s.mode = "pause"
                    else:
                        if s.cursor == len(data):
                            s.cursor = 1
                        s.mode = "play"
                        s.tick = monotonic()
                    st.rerun()
                if reset.button("First", width="stretch"):
                    s.cursor = 1
                    s.mode = "pause"
                    st.rerun()
                if end.button("Latest", width="stretch"):
                    s.mode = "follow"
                    st.rerun()
                speed.selectbox(
                    "Playback speed",
                    [10, 100, 500, 2000],
                    index=1,
                    format_func=lambda n: f"{integer(n)} tx/s",
                    key="speed",
                    label_visibility="collapsed",
                )
                clock.caption(f"Simulated time · {display_time(events.iloc[-1].second, config)}")
                feed(events, config)
        else:
            if s.mode == "play" or (s.mode == "follow" and state == "running"):
                s.mode = "pause"
                st.rerun()
            if tabs[1].open:
                with tabs[1]:
                    shap_view(events, config)
            elif tabs[2].open:
                with tabs[2]:
                    scenario(events, config)
            else:
                with tabs[3]:
                    drift_view(events, ref)
        st.caption(
            "Synthetic data · Fixed weights · # is the replay sequence"
            if DEMO
            else "IEEE-CIS · Test replay from Kaggle v21 · No labels used "
            "· # identifies the position in this replay"
        )
        if active and state != "running" and s.mode != "play":
            st.rerun()

    panel()


if __name__ == "__main__":
    main()
