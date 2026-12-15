"""Aggregate-only Day 11 outputs, with paired savings in USD."""


def plot_decisions(result, path, amounts, thresholds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    main = result["platt"]
    fixed = main["threshold"]
    teal, slate, orange = "#006D65", "#445773", "#C2641A"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.1))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.75, bottom=0.2, wspace=0.29)
    fig.text(0.075, 0.91, "Ngưỡng chặn và chi phí trên Calibration", weight="bold", fontsize=17)
    fig.text(
        0.075,
        0.84,
        f"{result['evaluated_rows']:,} giao dịch ngoài mẫu   •   Cùng xác suất Platt"
        "   •   Chặn khi xác suất đạt ngưỡng",
        color=slate,
        fontsize=11,
    )
    for ax in (left, right):
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.grid(axis="y", color="#DFE5EA")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    left.semilogx(amounts, thresholds, color=teal, linewidth=2.5, label="M3 theo số tiền")
    left.axhline(fixed, color=slate, linestyle="--", label=f"M2 cố định {fixed:.2%}")
    for amount, p in result["threshold_examples"].items():
        left.scatter(int(amount), p, color=teal, zorder=4)
        offset = (32, 8) if amount == "10" else (0, 17)
        left.annotate(
            f"{p:.2%}",
            (int(amount), p),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            color=teal,
            weight="bold",
        )
    left.set_xticks([1, 10, 100, 2000, 5000], ["1", "10", "100", "2.000", "5.000"])
    left.minorticks_off()
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.set_ylim(0, 1)
    left.set_xlabel("Giá trị giao dịch (USD, thang log)", labelpad=12)
    left.set_title("Ngưỡng chặn", loc="left", weight="bold", pad=12)
    left.legend(frameon=False)
    costs = [main[name]["cost"] for name in ("m2", "m3")]
    missed = [c["fn"] for c in costs]
    labels = ["M2 cố định", "M3 theo số tiền"]
    right.bar(labels, missed, width=0.48, color=slate, label="Bỏ lọt gian lận")
    right.bar(
        labels, [c["fp"] for c in costs], width=0.48, bottom=missed, color=orange, label="Chặn nhầm"
    )
    for i, cost in enumerate(costs):
        right.annotate(
            f"{cost['total']:,.2f}",
            (i, cost["total"]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            weight="bold",
        )
    right.set_ylim(0, max(c["total"] for c in costs) * 1.32)
    right.yaxis.set_major_formatter("{x:,.0f}")
    right.set_title("Chi phí theo nhãn thực tế (USD)", loc="left", weight="bold", pad=12)
    right.legend(frameon=False, ncols=2, loc="upper center")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def report(result):
    lines = [
        "# Ngày 11 · So sánh ngưỡng chặn",
        "",
        f"Kiểm tra cả {result['calibration_rows']:,} giao dịch Calibration. "
        f"Dùng {result['warmup_rows']:,} dòng đầu để chọn ngưỡng M2. "
        f"Chấm trên {result['evaluated_rows']:,} dòng tiếp theo, "
        f"gồm {result['evaluated_frauds']:,} ca gian lận.",
        "",
        "## Phần 1 · Ngưỡng động M3",
        "",
        "Chặn khi xác suất đạt hoặc vượt C_FP / (C_FP + C_FN).",
    ]
    for a, p in result["threshold_examples"].items():
        lines.append(f"- {int(a):,} USD → {p:.6%}")
    lines.extend(["", "![Ngưỡng và chi phí](decisions.png)", ""])
    for name, title in (("platt", "Phần 2 · Platt"), ("raw", "Phần 3 · Điểm thô đối chứng")):
        pair = result[name]
        bs = pair["bootstrap"]
        ci = bs["intervals"]["savings"]
        lines.extend(
            [
                f"## {title}",
                "",
                f"Ngưỡng M2 cố định ở {pair['threshold']:.8%} cho cả ba lượt.",
                "",
                "| Cách chặn | TP | FP | FN | TN | Recall | FPR | Chi phí (USD) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for key in ("m2", "m3"):
            s = pair[key]
            lines.append(
                f"| {key.upper()} | {s['tp']} | {s['fp']} | {s['fn']} | {s['tn']} | "
                f"{s['recall']:.2%} | {s['fpr']:.2%} | {s['cost']['total']:,.2f} |"
            )
        lines.extend(
            [
                "",
                f"Chi phí M2 trừ M3 bằng {pair['savings']:+,.2f} USD. "
                f"Khoảng bootstrap cặp {bs['confidence']:.0%} từ {ci['low']:+,.2f} "
                f"đến {ci['high']:+,.2f} USD trên {bs['blocks']} khối thời gian.",
                "",
                "| Lượt | Giao dịch | M2 (USD) | M3 (USD) | M2 − M3 (USD) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for f in pair["folds"]:
            lines.append(
                f"| {f['fold']} | {f['rows']} | {f['m2']:,.2f} | "
                f"{f['m3']:,.2f} | {f['savings']:+,.2f} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Phạm vi",
            "",
            "Platt được chọn trên cùng Calibration ở Ngày 10. Giả định có nhãn quá khứ "
            "khi bắt đầu mỗi lượt. Khoảng ước lượng giữ nguyên quyết định. Chưa chấm Test.",
            "",
            f"- GPU học Platt `{result['fit_device']}`",
            "- [Bảng quyết định riêng tư](decisions.parquet) · [Kết quả](metrics.json)",
            "",
        ]
    )
    return "\n".join(lines)
