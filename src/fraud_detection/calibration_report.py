"""Day 10 tables and diagram, always based on the same held-out transactions."""

import numpy as np

from fraud_detection.calibration import METHODS

NAMES = {"raw": "Điểm thô", "platt": "Platt", "isotonic": "Isotonic"}
COLORS = {"raw": "#586883", "platt": "#006D65", "isotonic": "#BD5309"}


def plot_reliability(result, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.19, wspace=0.28)
    fig.text(0.07, 0.92, "Xác suất dự báo và tỷ lệ gian lận thực tế", weight="bold", fontsize=17)
    fig.text(
        0.07,
        0.86,
        f"{result['evaluated_rows']:,} giao dịch ngoài mẫu trong Calibration"
        "   •   3 khối thời gian   •   10 khoảng xác suất",
        color="#435168",
        fontsize=11,
    )
    left.plot([0, 1], [0, 1], ls="--", lw=1.4, color="#8C98A4", label="Hiệu chỉnh hoàn hảo")
    for i, name in enumerate(METHODS):
        rows = result["diagram"][name]
        used = [b for b in rows if b["rows"]]
        left.plot(
            [b["mean_p"] for b in used],
            [b["rate"] for b in used],
            marker=("o", "s", "^")[i],
            markersize=5,
            color=COLORS[name],
            label=NAMES[name],
        )
        count = np.array([b["rows"] for b in rows])
        right.bar(np.arange(10) + (i - 1) * 0.26, count, width=0.24, color=COLORS[name])
    left.set(
        xlabel="Xác suất trung bình trong khoảng",
        ylabel="Tỷ lệ gian lận quan sát",
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
    )
    left.xaxis.set_major_formatter(PercentFormatter(1))
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.legend(frameon=False, loc="upper left", fontsize=9)
    right.set(
        yscale="log", xlabel="Cận dưới của khoảng xác suất", ylabel="Số giao dịch (thang log)"
    )
    right.set_xticks(range(10), [f"{10 * i}%" for i in range(10)], fontsize=9)
    for ax, title in [(left, "Đường hiệu chỉnh"), (right, "Phân bố điểm dự báo")]:
        ax.set_title(title, loc="left", fontweight="bold", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    fig.text(
        0.07,
        0.04,
        "Điểm gần đường chéo biểu thị xác suất sát thực tế hơn. Khoảng trống không có giao dịch.",
        fontsize=10,
        color="#435168",
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)


def report(r):
    name = r["winner"]
    lines = [
        "# Ngày 10 · Hiệu chỉnh xác suất",
        "",
        f"**Chọn {NAMES[name]}** theo Brier thấp nhất trên cùng {r['evaluated_rows']:,} "
        f"giao dịch, gồm {r['evaluated_frauds']:,} ca gian lận. "
        f"Điểm gốc từ LightGBM phiên GPU 14. Thiết bị hiệu chỉnh là {r['fit_device']}.",
        "",
        "## Phần 1 · Chia theo thời gian trong Calibration",
        "",
        f"Giữ {r['warmup_rows']:,} dòng đầu làm lịch sử ban đầu. Mỗi lượt chỉ dùng nhãn "
        "của các giây trước khối chấm. Đây là kiểm định ngoại tuyến giả định đã có nhãn. "
        "Không mô phỏng độ trễ nhãn 30 ngày. Chưa chấm điểm Test.",
        "",
        "| Lượt | Dòng học | Dòng chấm | Gian lận | Brier thô | Brier Platt | Brier Isotonic |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for f in r["folds"]:
        vals = " | ".join(f"{f['metrics'][k]['brier']:.8f}" for k in METHODS)
        lines.append(
            f"| {f['fold']} | {f['fit_rows']:,} | {f['rows']:,} | {f['frauds']:,} | {vals} |"
        )
    lines += [
        "",
        "## Phần 2 · So sánh trên các dòng ngoài mẫu",
        "",
        "| Phương án | Brier | ECE 10 khoảng | ECE 20 khoảng | ECE 50 khoảng |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for k in METHODS:
        m = r["metrics"][k]
        lines.append(
            f"| {NAMES[k]} | {m['brier']:.8f} | {m['ece']:.8f} | "
            f"{m['ece_20']:.8f} | {m['ece_50']:.8f} |"
        )
    b = r["bootstrap"]
    lines += [
        "",
        "Brier và ECE càng thấp càng tốt. ECE dùng khoảng đều và trọng số theo số dòng.",
        "",
        "![Biểu đồ hiệu chỉnh](reliability.png)",
        "",
        "## Phần 3 · Mức giảm Brier so với điểm thô",
        "",
        f"Lấy mẫu cặp {b['resamples']:,} lần theo {b['blocks']} khối thời gian. "
        f"Khoảng phân vị {b['confidence']:.0%} giữ nguyên dự đoán đã tính.",
        "",
        "| Phương án | Mức giảm | Cận dưới | Cận trên |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k, ci in b["raw_minus_calibrated"].items():
        gain = r["metrics"]["raw"]["brier"] - r["metrics"][k]["brier"]
        lines.append(f"| {NAMES[k]} | {gain:+.8f} | {ci['low']:+.8f} | {ci['high']:+.8f} |")
    lines += [
        "",
        "## Phần 4 · Sử dụng kết quả",
        "",
        f"Dùng cột `{name}` trong `calibration_oof.parquet` để phân tích trên Calibration. "
        "Tệp `calibrator.json` dùng cho giao dịch về sau. Phương án được khóa sau khi "
        f"so sánh rồi áp dụng quy trình cuối trên {r['calibration_rows']:,} dòng Calibration. "
        "Không dùng dự đoán khớp lại toàn bộ tập để báo cáo chất lượng trên chính tập đó.",
        "",
        "Chỉ số dùng để chọn phương án có thể lạc quan. "
        "Bảng chi tiết từng khối và từng khoảng xác suất nằm trong `metrics.json`.",
        "",
    ]
    return "\n".join(lines)
