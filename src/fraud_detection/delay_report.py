"""Vietnamese aggregate reports for the delayed-label replay."""

from datetime import datetime

import numpy as np

from fraud_detection.sensitivity_report import number


def _date(iso):
    return datetime.fromisoformat(iso).strftime("%d/%m")


def _value(metric, digits=6):
    return "—" if metric is None else number(metric, digits)


def conclusion(report):
    changes = report["vs_week_1"]
    if not changes:
        return "Chưa đủ hai tuần trọn vẹn đã nhận nhãn để đánh giá thay đổi ECE."
    flagged = [str(change["week"]) for change in changes if change["deterioration"]]
    if flagged:
        return "Có tín hiệu suy giảm hiệu chỉnh ở tuần " + ", ".join(flagged) + "."
    return "Chưa đủ bằng chứng để xác định tuần bắt đầu suy giảm hiệu chỉnh xác suất."


def summary(report):
    lines = [
        "# Ngày 20 · Theo dõi xác suất LightGBM khi nhãn đến trễ",
        "",
        f"Tại {report['as_of']} (giả lập), có {number(report['eligible'], 0)} giao dịch "
        f"đủ {report['delay_days']} ngày tuổi và {number(report['pending'], 0)} đang chờ. "
        f"Chỉ nhận nhãn cho giao dịch xảy ra đến hết giây {report['cutoff_inclusive']}.",
        "",
        conclusion(report),
        "",
        "![Hiệu năng theo ngày và tuần](performance.png)",
        "",
        "| Tuần | Đủ tuổi | Đang chờ | PR-AUC | Brier | ECE10 | ECE20 | ECE50 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, week in enumerate(report["weeks"], 1):
        metrics = week["metrics"] or {}
        values = [_value(metrics.get(k)) for k in ("pr_auc", "brier", "ece10", "ece20", "ece50")]
        label = f"{i}" + (" (ngắn)" if week["partial"] else "")
        lines.append(
            f"| {label} | {number(week['eligible'], 0)} | {number(week['pending'], 0)} | "
            + " | ".join(values)
            + " |"
        )
    for change in report["vs_week_1"]:
        lo, hi = change["ece10_interval"]
        lines.extend(
            [
                "",
                f"ECE10 tuần {change['week']} trừ tuần 1 bằng {_value(change['delta']['ece10'])}. "
                f"Khoảng bootstrap {number(100 * report['bootstrap']['confidence'], 0)}% "
                f"từ {_value(lo)} đến {_value(hi)}.",
            ]
        )
    lines.extend(
        [
            "",
            "Các chỉ số chỉ dùng nhãn đã đến. Dấu — nghĩa là chưa có nhãn hoặc không đủ hai "
            "lớp để đo khả năng xếp hạng. Chỉ so sánh các tuần đủ 7 ngày đã chờ hết hạn nhãn.",
            "",
            "Dùng điểm thô đã lưu trên Calibration. Đây là mô phỏng độ trễ ở bước giám sát. "
            "Xem [thống kê theo ngày và tuần](metrics.json).",
        ]
    )
    return "\n".join(lines) + "\n"


def plot(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    navy, slate = "#112E46", "#50677C"
    days, weeks = report["days"], report["weeks"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True)
    fig.subplots_adjust(left=0.105, right=0.962, top=0.765, bottom=0.135, hspace=0.45)
    fig.text(0.05, 0.944, "Hiệu năng và độ chính xác của xác suất", size=21, weight="bold", c=navy)
    fig.text(
        0.05,
        0.9,
        f"LightGBM  /  Calibration   •   Trễ nhãn {report['delay_days']} ngày"
        f"   •   Đủ tuổi {number(report['eligible'], 0)} / {number(report['seen'], 0)} giao dịch",
        size=11,
        c=slate,
    )
    if not report["eligible"]:
        for ax in axes:
            ax.set_axis_off()
        fig.text(0.5, 0.54, "Chưa có giao dịch đủ tuổi", size=19, ha="center", c=navy)
        fig.text(0.5, 0.46, "Thời điểm giả lập " + report["as_of"], ha="center", c=slate)
    else:
        groups = [
            ("pr_auc", "PR-AUC ↑", "#1561A1", 3),
            ("brier", "Brier ↓", "#097568", 4),
            ("ece10", "ECE với 10 khoảng ↓", "#AC4B1C", 4),
        ]
        for ax, (key, title, color, decimals) in zip(axes, groups, strict=True):
            ax.set_xlim(-0.5, len(days) - 0.5)
            ax.set_title(title, loc="left", weight="bold", color=color, fontsize=12, pad=8)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9, colors=slate, pad=8)
            ax.grid(axis="y", color="#DFE7EF", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _, d=decimals: number(x, d)))
            daily = [(d["metrics"] or {}).get(key) for d in days]
            weekly = [(w["metrics"] or {}).get(key) for w in weeks]
            points = [v for v in daily + weekly if v is not None]
            if points:
                spread = max(max(points) - min(points), 0.001)
                ax.set_ylim(max(0, min(points) - spread * 0.15), max(points) + spread * 0.24)
            else:
                ax.set_yticks([])
                ax.text(0.5, 0.5, "Chưa đủ hai lớp", ha="center", transform=ax.transAxes, c=slate)
            for i, week in enumerate(weeks):
                left, right = 7 * i - 0.5, min(7 * (i + 1), len(days)) - 0.5
                mid = (left + right) / 2
                if i % 2:
                    ax.axvspan(left, right, color="#F2F6FA", zorder=-1)
                if ax is axes[0]:
                    note = " · chưa đủ tuần" if week["partial"] else ""
                    if not week["released"]:
                        note += " · chờ nhãn"
                    ax.text(
                        mid,
                        1.56,
                        f"Tuần {i + 1}{note}",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        color=navy,
                        size=11,
                        weight="bold",
                    )
                    release = datetime.fromisoformat(week["available_at"])
                    ax.text(
                        mid,
                        1.38,
                        f"Mốc đủ nhãn {release:%d/%m lúc %H:%M:%S}",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        color=slate,
                        size=9,
                    )
                if weekly[i] is None or not week["released"]:
                    continue
                ax.hlines(
                    weekly[i],
                    left + 0.12,
                    right - 0.12,
                    colors=color,
                    linewidth=2.6,
                    linestyles="dashed" if week["partial"] else "solid",
                )
                ax.text(
                    mid,
                    weekly[i],
                    number(weekly[i], decimals),
                    ha="center",
                    va="center",
                    weight="bold",
                    fontsize=10,
                    color=color,
                    zorder=5,
                    bbox={"facecolor": "white", "edgecolor": color, "boxstyle": "round,pad=0.3"},
                )
            ax.plot(
                range(len(days)),
                np.array(daily, dtype=float),
                color=color,
                alpha=0.52,
                linewidth=1.3,
                marker="o",
                markersize=5,
                markeredgecolor="white",
            )
        ticks = np.arange(0, len(days), 2)
        axes[-1].set_xticks(ticks, [_date(days[i]["start"]) for i in ticks])
        fig.text(
            0.05,
            0.06,
            "Ngày bắt đầu mỗi khối 24 giờ (giả lập)   •   Điểm là chỉ số từng ngày."
            "   Đường ngang tính trên cả tuần, nét đứt cho tuần chưa trọn vẹn.",
            size=10,
            c=slate,
        )
    fig.text(0.05, 0.021, conclusion(report), size=10, c=navy, weight="bold")
    fig.savefig(path, dpi=145, facecolor="white")
    plt.close(fig)
