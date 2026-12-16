"""Local, read-only Streamlit viewer for the Day 21 simulator."""

import argparse
import json
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from time import monotonic

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.playback import ACTIONS, amount_psi, compare_costs, current_run, snapshot, status
from fraud_detection.config import load_config
from fraud_detection.sensitivity_report import number

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"APPROVE": "#098779", "STEP_UP": "#d59020", "BLOCK": "#d64a60"}
FLOW = "Luồng giao dịch"


def integer(n):
    return number(n, 0)


def pill(action):
    return f'<span class="pill {action}">{ACTIONS[action]}</span>'


def title(name):
    st.html(f'<div class="section">{name}</div>')


def display_time(second, config):
    origin = datetime.fromisoformat(config["simulated_origin"])
    return (origin + timedelta(seconds=int(second))).strftime("%d/%m · %H:%M:%S")


def header(label):
    st.html(f"""
    <div class="shell"><div class="shell-title">
    <div class="logo"></div><div><div class="kicker">IEEE-CIS &nbsp; / &nbsp; FRAUD DETECTION</div>
    <div class="page-title">Giám sát giao dịch</div></div></div>
    <div class="signal">{label}</div></div>""")


def metrics(events, total):
    count = events["action"].value_counts()
    cards = [
        (
            "Đã phát",
            len(events),
            f"trong {integer(total)} giao dịch",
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
                f"{number(100 * n / len(events))}% lượt đã phát",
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
        label = escape(reason["label"])
        rows += f"""<div class="reason"><div class="rowline"><strong>{label}</strong>
        <b>+{number(reason["contribution"], 3)}</b></div>
        <div class="track"><span style="background:#d64a60;width:{size}%"></span></div></div>"""
    if not rows:
        rows = '<div class="note">Không có cột đóng góp dương.</div>'
    st.html(f"""<div class="panel"><div class="card-top"><div class="section">
        Giao dịch #{integer(seq)}</div>{pill("BLOCK")}</div>
        <div class="muted">{display_time(event.second, config)} · Giờ giả lập</div>
        <div class="pairs"><div><div class="muted">Rủi ro sau Platt</div>
        <b>{number(event.probability * 100)}%</b></div><div><div class="muted">Số tiền (USD)</div>
        <b>{number(event.amount)}</b></div></div>
        <div class="kicker">SHAP &nbsp; / &nbsp; YẾU TỐ TĂNG ĐIỂM</div>{rows}
        <div class="note">Đơn vị log-odds trước Platt. Độ dài thanh tính theo đóng góp
        dương lớn nhất trong giao dịch.</div></div>""")


def feed(events, config):
    left, right = st.columns([1.7, 1], gap="medium")
    with left:
        title("Rủi ro theo thứ tự giao dịch")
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
                    alt.Tooltip("seq:Q", title="Thứ tự"),
                    alt.Tooltip("time:N", title="Giả lập"),
                    alt.Tooltip("amount:Q", title="USD", format=".2f"),
                    alt.Tooltip("probability:Q", title="Rủi ro", format=".2%"),
                    alt.Tooltip("label:N", title="Quyết định"),
                ],
            )
            .properties(height=288)
        )
        st.altair_chart(chart, width="stretch")
        st.caption(f"{len(points)} giao dịch mới nhất · Xác suất sau Platt · Thời gian giả lập")
    with right:
        blocked = events[events.action == "BLOCK"]
        if len(blocked):
            explain(blocked.index[-1], blocked.iloc[-1], config)
        else:
            st.info("Chưa có giao dịch bị chặn trong đoạn đã phát.")
    col, selector = st.columns([2, 1])
    col.html('<div class="section">Giao dịch gần nhất</div>')
    choice = selector.selectbox(
        "Lọc quyết định",
        ["Tất cả quyết định", *ACTIONS.values()],
        label_visibility="collapsed",
        key="action_filter",
    )
    visible = (
        events if choice == "Tất cả quyết định" else events[events.action.map(ACTIONS) == choice]
    )
    rows = ""
    for row in visible.tail(20).iloc[::-1].itertuples():
        prior = "—" if pd.isna(row.prior_hour) else integer(row.prior_hour)
        rows += f"""<tr><td>#{integer(row.Index)}</td><td>{display_time(row.second, config)}</td>
        <td>{number(row.amount)}</td><td>{prior}</td><td>{number(row.probability * 100)}%</td>
        <td>{pill(row.action)}</td></tr>"""
    if not rows:
        st.info("Chưa có giao dịch phù hợp với bộ lọc.")
    else:
        st.html(f"""<div class="panel feed"><table><thead><tr><th>Thứ tự</th>
        <th>Thời gian giả lập</th><th>Số tiền (USD)</th><th>Cùng UID trong 1 giờ trước</th>
        <th>Rủi ro</th><th>Quyết định</th></tr></thead><tbody>{rows}</tbody></table></div>""")


def shap_view(events, config):
    blocked = events[events.action == "BLOCK"]
    if blocked.empty:
        st.info("Chưa có giao dịch bị chặn. Phát thêm giao dịch để xem SHAP.")
        return
    title("Vì sao điểm rủi ro tăng?")
    seq = st.selectbox(
        "Giao dịch đã chặn · tìm theo số thứ tự",
        blocked.index[::-1].tolist(),
        format_func=lambda n: f"#{n}   ·   {number(blocked.at[n, 'amount'])} USD",
    )
    row = blocked.loc[seq]
    data = json.loads(row.explanation)
    a, b = st.columns([1, 1.3], gap="large")
    with a:
        explain(seq, row, config)
    with b:
        title("Từ điểm LightGBM đến hành động M4")
        entries = [("Giá trị nền", data["base_value"])]
        entries.extend((r["feature"], r["contribution"]) for r in data["reasons"])
        entries.extend(
            [("Đóng góp còn lại", data["other_contribution"]), ("Tổng log-odds", data["raw_score"])]
        )
        st.html(
            "".join(
                f'<div class="rowline">{escape(name)}<strong>{number(v, 5)}</strong></div>'
                for name, v in entries
            )
        )
        st.write(
            f"Xác suất thô **{number(100 * row.raw)}%** · "
            f"Sau Platt **{number(100 * row.probability)}%**"
        )
        scenario = compare_costs(events.loc[[seq]], config["cost_matrix"], config["step_up"])
        st.caption("Chi phí kỳ vọng của từng hành động theo cấu hình gốc (USD)")
        st.html(
            "".join(
                f'<div class="rowline">{pill(code)}<strong>{number(v[0])}</strong></div>'
                for code, v in scenario["costs"].items()
            )
        )
        st.caption(
            "SHAP mô tả đóng góp vào điểm mô hình. M4 còn xét số tiền và chi phí. "
            "Nhãn gian lận được giữ riêng."
        )


def reset_costs():
    for key in ("base", "fp", "fn", "fee", "rate", "abandon"):
        st.session_state.pop("cost_" + key, None)


def scenario(events, config):
    title("Thử thay đổi ma trận chi phí")
    st.caption(
        "Chỉ mô phỏng trên đoạn đã phát. Giữ nguyên xác suất, quyết định API và cấu hình đã khóa."
    )
    cm, step = config["cost_matrix"].copy(), config["step_up"].copy()
    controls, results = st.columns([1, 1.55], gap="large")
    with controls:
        cm["false_positive_base"] = st.slider(
            "Phí chặn nhầm (USD)", 0.5, 30.0, cm["false_positive_base"], 0.5, key="cost_base"
        )
        cm["false_positive_amount_rate"] = (
            st.slider(
                "Tổn thất chặn nhầm theo số tiền",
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
                "Tổn thất bỏ lọt theo số tiền",
                0,
                200,
                round(cm["false_negative_amount_rate"] * 100),
                format="%d%%",
                key="cost_fn",
            )
            / 100
        )
        step["c_su"] = st.slider(
            "Phí mỗi lần xác thực (USD)", 0.0, 10.0, step["c_su"], 0.25, key="cost_fee"
        )
        step["r"] = (
            st.slider(
                "Gian lận được ngăn khi xác thực",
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
                "Khách hợp lệ bỏ giao dịch khi xác thực",
                0,
                100,
                round(step["a"] * 100),
                format="%d%%",
                key="cost_abandon",
            )
            / 100
        )
        st.button("Khôi phục cấu hình M4", on_click=reset_costs)
    with results:
        result = compare_costs(events, cm, step)
        st.metric("Quyết định thay đổi", integer(result["changed"]))
        table = []
        for code, label in ACTIONS.items():
            old = int((events.action == code).sum())
            new = int((result["actions"] == code).sum())
            table.append({"Quyết định": label, "Gốc": old, "Mô phỏng": new, "Thay đổi": new - old})
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        x, y = st.columns(2)
        x.metric("Giữ hành động gốc (USD)", number(result["current_cost"]))
        y.metric("Đổi theo kịch bản (USD)", number(result["scenario_cost"]))
        st.caption(
            "Hai tổng chi phí kỳ vọng sử dụng cùng giả định đang chọn. "
            "Đây là ước tính từ xác suất, chưa đo thiệt hại thực tế."
        )
        n = st.number_input(
            "Xem từng giao dịch theo thứ tự",
            min_value=1,
            max_value=len(events),
            value=len(events),
            step=1,
        )
        chosen = result["actions"][n - 1]
        st.html(
            f'<div class="rowline">Gốc {pill(events.at[n, "action"])} Mô phỏng {pill(chosen)}</div>'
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
    archive = drift_archive()
    threshold = archive["threshold"]
    psi, p, q = amount_psi(reference, events.bucket.to_numpy())
    title("Phân phối số tiền · Test đã phát so với Train")
    verdict = "Vượt ngưỡng" if psi > threshold else "Trong ngưỡng"
    a, b = st.columns([1, 3])
    with a:
        st.metric("PSI của TransactionAmt", number(psi, 5))
        st.write(f"**{verdict}**")
        st.caption(
            f"Cảnh báo khi PSI > {number(threshold, 1)}. Tính trên {integer(len(events))} "
            f"giao dịch đã phát so với {integer(sum(reference))} giao dịch Train."
        )
    with b:
        levels = np.flatnonzero(p + q > 0)
        chart = pd.DataFrame(
            {
                "Nhóm": np.tile(np.arange(1, len(levels) + 1), 2),
                "Tỷ lệ": np.concatenate([p[levels], q[levels]]),
                "Nguồn": np.repeat(["Train", "Test đã phát"], len(levels)),
            }
        )
        st.altair_chart(
            alt.Chart(chart)
            .mark_bar()
            .encode(
                x=alt.X(
                    "Nhóm:O", title="Nhóm số tiền theo thứ tự tăng dần", axis=alt.Axis(labelAngle=0)
                ),
                xOffset="Nguồn:N",
                y=alt.Y("Tỷ lệ:Q", axis=alt.Axis(format=".0%")),
                color=alt.Color(
                    "Nguồn:N",
                    scale=alt.Scale(domain=["Train", "Test đã phát"], range=["#89a4ba", "#087a72"]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["Nhóm:O", "Nguồn:N", alt.Tooltip("Tỷ lệ:Q", format=".2%")],
            )
            .properties(height=245),
            width="stretch",
        )
    st.divider()
    title("Báo cáo Ngày 19 · Calibration so với Train")
    st.caption(
        "Bảng lịch sử cố định của Evidently. Chỉ biểu đồ số tiền ở trên thay đổi theo vị trí phát."
    )
    labels = [
        f"Tuần {i + 1}" + (" · chưa đủ tuần" if w["partial"] else "")
        for i, w in enumerate(archive["weeks"])
    ]
    c, d, e = st.columns([1.2, 1.6, 1])
    choice = c.selectbox("Khoảng Calibration", labels)
    week = labels.index(choice)
    search = d.text_input("Tìm cột", placeholder="Ví dụ id_13")
    with e:
        st.write("")
        only = st.checkbox("Chỉ cảnh báo", value=True)
    rows = []
    for feature in archive["features"]:
        w = feature["weeks"][week]
        if (only and not w["alert"]) or search.strip().lower() not in feature["name"].lower():
            continue
        rows.append(
            {
                "Cột": feature["name"],
                "PSI": w["psi"],
                "W1 gốc": w["wasserstein"],
                "W1 chuẩn": w["normalized"],
                "Thiếu Train (%)": 100 * feature["train_missing"],
                "Thiếu tuần (%)": 100 * w["missing"],
                "Trạng thái": "Cảnh báo" if w["alert"] else "Trong ngưỡng",
            }
        )
    w = archive["weeks"][week]
    st.caption(
        f"{integer(w['rows'])} giao dịch · {w['alerts']} cột cảnh báo · W1 chỉ áp dụng cho cột số"
    )
    if rows:
        table = pd.DataFrame(rows).sort_values("PSI", ascending=False)
        for name in ("W1 gốc", "W1 chuẩn"):
            table[name] = table[name].map(lambda x: "—" if pd.isna(x) else number(x, 5))
        st.dataframe(table, hide_index=True, width="stretch")
    else:
        st.info("Không có cột phù hợp.")


@st.cache_resource(max_entries=2)
def completed(path):
    return snapshot(path)


def main():
    st.set_page_config(page_title="Giám sát giao dịch · IEEE-CIS", layout="wide")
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
        header("Chờ dữ liệu")
        st.info("Chưa có phiên mô phỏng. Chạy make reproduce-day21 ở thư mục dự án.")
        st.button("Tải lại")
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
            header("Chờ lô đầu tiên")
            if state == "failed":
                st.error("Phiên phát lại đã dừng sau lỗi. Hãy kiểm tra trình mô phỏng.")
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
            st.warning("Phiên bị gián đoạn. Các số dưới đây chỉ gồm những lô đã ghi.")
        label = {
            "play": "Đang phát",
            "pause": "Tạm dừng",
            "follow": {
                "complete": "Đã phát đủ",
                "running": "Đang nhận từ API",
                "failed": "Bị gián đoạn",
            }[state],
        }[s.mode]
        header("M4 &nbsp; · &nbsp; " + label)
        events = data.iloc[: s.cursor]
        metrics(events, total)
        tabs = st.tabs([FLOW, "SHAP", "Ma trận chi phí", "Drift"], key="view", on_change="rerun")
        if tabs[0].open:
            with tabs[0]:
                start, reset, end, speed, clock = st.columns(
                    [1.05, 1, 1, 1.25, 2.2], vertical_alignment="center"
                )
                playing = s.mode == "play" or (s.mode == "follow" and state == "running")
                if start.button(
                    "Tạm dừng" if playing else "Phát lại" if s.cursor == len(data) else "Tiếp tục",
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
                if reset.button("Về đầu", width="stretch"):
                    s.cursor = 1
                    s.mode = "pause"
                    st.rerun()
                if end.button("Mới nhất", width="stretch"):
                    s.mode = "follow"
                    st.rerun()
                speed.selectbox(
                    "Tốc độ phát",
                    [10, 100, 500, 2000],
                    index=1,
                    format_func=lambda n: f"{integer(n)} GD/giây",
                    key="speed",
                    label_visibility="collapsed",
                )
                clock.caption(f"Giả lập · {display_time(events.iloc[-1].second, config)}")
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
            "IEEE-CIS · Test phát lại từ Kaggle phiên 21 · Không sử dụng nhãn "
            "· # là số thứ tự trong phiên"
        )
        if active and state != "running" and s.mode != "play":
            st.rerun()

    panel()


if __name__ == "__main__":
    main()
