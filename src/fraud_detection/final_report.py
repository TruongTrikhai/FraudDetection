"""Aggregate-only reporting for the final ablation and the preflight run."""

from fraud_detection.sensitivity_report import number

LABELS = {
    "B0": "XGBoost",
    "B1": "LightGBM",
    "B2": "LightGBM, ngưỡng tối ưu",
    "M0": "LightGBM tinh chỉnh",
    "M1": "M0, ngưỡng tối ưu",
    "M2": "Platt, ngưỡng cố định",
    "M3": "Ngưỡng động",
    "M4": "Xác thực mô phỏng",
}


def percent(value):
    return number(value * 100) + "%"


def interval(row):
    return f"[{number(row['low'])} đến {number(row['high'])}]"


def plot(summary, path, split):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    policies = summary["policies"]
    pairs = summary["comparisons"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6.7), sharey=True)
    fig.subplots_adjust(left=0.233, right=0.97, bottom=0.17, top=0.755, wspace=0.16)
    fig.text(
        0.045, 0.91, f"Chi phí và chênh lệch so với B2 trên {split}", fontsize=18, weight="bold"
    )
    fig.text(
        0.045,
        0.847,
        f"{number(summary['rows'], 0)} giao dịch   •   Nghìn USD"
        "   •   Khoảng bootstrap cặp 95% theo khối 24 giờ",
        color="#40536D",
        fontsize=11,
    )
    left.set_title("Tổng chi phí", loc="left", weight="bold", pad=14)
    right.set_title("B2 trừ từng chính sách", loc="left", weight="bold", pad=14)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE5EA")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: number(v, 0)))
    left.set_yticks(range(len(LABELS)), [f"{k}   {v}" for k, v in LABELS.items()])
    left.invert_yaxis()
    right.axvline(0, color="#56687D", lw=1.2, ls="--")
    for i, name in enumerate(LABELS):
        row = policies[name]
        value = row["total"] / 1000
        color = {"B2": "#314D76", "M3": "#107B70", "M4": "#AC511B"}.get(name, "#8097AC")
        left.barh(i, value, height=0.56, color=color)
        left.annotate(
            number(value, 1),
            (value, i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
        )
        if name == "B2":
            right.text(
                0,
                i,
                "  Mốc B2  ",
                ha="center",
                va="center",
                color=color,
                bbox={"facecolor": "white", "edgecolor": "none"},
            )
            continue
        diff = pairs[f"B2-{name}"]
        right.hlines(i, diff["low"] / 1000, diff["high"] / 1000, color=color, lw=3)
        right.scatter(diff["savings"] / 1000, i, color=color, s=64, zorder=3)
    left.set_xlim(0, max(1, max(p["total"] for p in policies.values()) / 1000) * 1.23)
    right.margins(x=0.08)
    fig.text(
        0.045,
        0.055,
        "Phía dương của đồ thị bên phải biểu thị chi phí thấp hơn B2."
        "   •   Kết quả xác thực của M4 là giả định.",
        color="#40536D",
        fontsize=10,
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)


def report(summary):
    split = "Test" if summary["evaluation_split"] == "test" else "Calibration"
    policies, pairs = summary["policies"], summary["comparisons"]
    bs = summary["bootstrap"]
    primary = pairs["B2-M4"]
    change = "thấp hơn" if primary["savings"] > 0 else "cao hơn"
    comparison = (
        f"{change} B2 {number(abs(primary['savings']))} USD" if primary["savings"] else "bằng B2"
    )
    lines = [
        f"# Kết quả trên {split} theo thời gian",
        "",
        f"**Chi phí mô phỏng M4 {comparison}.** Khoảng bootstrap 95% của B2 trừ M4 "
        f"là {interval(primary)} USD. Kết quả phụ thuộc giả định xác thực.",
        "",
        f"Cả tám chính sách dùng chung {number(summary['rows'], 0)} giao dịch, "
        f"gồm {number(summary['frauds'], 0)} nhãn gian lận. Mã hóa trên Train, "
        "ngưỡng và tham số chọn trước khi chấm Test.",
        "",
        "## Chi phí và chênh lệch theo cặp",
        "",
        "Đơn vị USD. Khoảng 95% của chi phí phản ánh biến động của từng chính sách. "
        "Chênh lệch dương nghĩa là tiết kiệm so với B2. "
        "Trên cùng các khối bootstrap, B2 trừ chính nó luôn bằng 0.",
        "",
        "| Mã | Chính sách | Chi phí | Khoảng 95% của chi phí | B2 trừ chi phí "
        "| Khoảng 95% của chênh lệch |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, label in LABELS.items():
        item = policies[name]
        if name == "B2":
            delta = "0,00 | [0,00 đến 0,00]"
        else:
            diff = pairs[f"B2-{name}"]
            delta = f"{number(diff['savings'])} | {interval(diff)}"
        lines.append(
            f"| {name} | {label} | {number(item['total'])} "
            f"| {interval(item['interval'])} | {delta} |"
        )
    lines.extend(
        [
            "",
            "![Chi phí và khoảng bootstrap](ablation.png)",
            "",
            "## Chất lượng xác suất",
            "",
            "Các chính sách dùng chung điểm có cùng chỉ số xếp hạng. Recall ở FPR ≤ 1% là "
            "chỉ số mô tả đường ROC. Không dùng điểm cắt đó để chọn hành động.",
            "",
            "| Điểm | PR-AUC | AP | Brier | Recall khi FPR ≤ 1% | FPR tại điểm đó |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, key in (
        ("B0", "xgboost"),
        ("B1, B2", "default"),
        ("M0, M1", "tuned"),
        ("M2, M3, M4", "platt"),
    ):
        r = summary["scores"][key]
        lines.append(
            f"| {label} | {number(r['pr_auc'], 6)} | {number(r['average_precision'], 6)} "
            f"| {number(r['brier'], 6)} | {percent(r['recall_at_fpr'])} "
            f"| {percent(r['achieved_fpr'])} |"
        )
    lines.extend(
        [
            "",
            "## Hành động tại ngưỡng đã khóa",
            "",
            "| Mã | Duyệt | Chặn | Xác thực | Chặn đúng | Chặn nhầm | Duyệt nhầm | Recall | FPR |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, row in policies.items():
        counts = " | ".join(
            number(row[k], 0) for k in ("approved", "blocked", "step_up", "tp", "fp", "fn")
        )
        rates = (
            "— | —"
            if name == "M4"
            else (
                f"{percent(row['tp'] / summary['frauds'])} | "
                f"{percent(row['fp'] / (summary['rows'] - summary['frauds']))}"
            )
        )
        lines.append(f"| {name} | {counts} | {rates} |")
    m4 = policies["M4"]
    lines.extend(
        [
            "",
            f"M4 yêu cầu xác thực {percent(m4['step_up'] / summary['rows'])} giao dịch. "
            f"Trong nhóm này có {number(m4['step_up_frauds'], 0)} nhãn gian lận và "
            f"{number(m4['step_up_legitimate'], 0)} nhãn hợp lệ. Các cột chặn đúng, "
            "chặn nhầm và duyệt nhầm chỉ tính hành động trực tiếp. Không có kết quả "
            "xác thực để đo Recall hoặc FPR cuối cùng của M4.",
            "",
            "## Phân rã chênh lệch",
            "",
            "| So sánh | Chi phí bên trái trừ bên phải (USD) | Khoảng 95% (USD) |",
            "| --- | ---: | ---: |",
        ]
    )
    for key in ("B1-B2", "B1-M0", "B2-M1", "M0-M1", "M1-M2", "M2-M3", "M3-M4"):
        diff = pairs[key]
        lines.append(f"| {key} | {number(diff['savings'])} | {interval(diff)} |")
    lines.extend(
        [
            "",
            f"Bootstrap dùng {number(bs['resamples'], 0)} lần lấy mẫu từ {bs['blocks']} khối "
            f"24 giờ, seed {bs['seed']}. Mỗi cặp dùng cùng các khối và được quy về số giao dịch "
            "gốc. Khoảng tính riêng cho từng so sánh, giữ nguyên mô hình và giả định chi phí.",
            "",
            "STEP_UP là mô phỏng với 1 USD cho mỗi lượt, ngăn 70% giao dịch gian lận và "
            "khiến 5% khách hợp lệ trong nhóm xác thực bỏ giao dịch. Không có quan sát về "
            "hiệu quả xác thực thực tế. Không quy riêng thay đổi từ M1 sang M2 cho Platt "
            "vì cả ngưỡng cũng thay đổi.",
            "",
        ]
    )
    return "\n".join(lines)


def render(summary, out):
    split = "Test" if summary["evaluation_split"] == "test" else "Calibration"
    plot(summary, out / "ablation.png", split)
    (out / "README.md").write_text(report(summary), encoding="utf-8", newline="\n")
