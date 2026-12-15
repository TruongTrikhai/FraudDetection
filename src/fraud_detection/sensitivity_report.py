"""Public summary of the STEP_UP simulation, containing only aggregate results."""

import numpy as np


def number(x, digits=2):
    return f"{x:,.{digits}f}".translate(str.maketrans(",.-", ".,−"))


def plot_grid(result, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    rows = result["grid"]
    keys = ("savings", "frozen_savings")
    limit = max(1, max(abs(row[key]) for row in rows for key in keys))
    cmap = LinearSegmentedColormap.from_list("loss", ["#AC451D", "#F8F6F1", "#00685F"])
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 7.3))
    fig.subplots_adjust(left=0.145, right=0.97, bottom=0.13, top=0.73, wspace=0.13)
    fig.text(0.04, 0.93, "Mức giảm chi phí khi thêm xác thực", weight="bold", fontsize=18)
    fig.text(
        0.04,
        0.877,
        "M3 trừ M4 (USD)   •   Giá trị dương nghĩa là M4 rẻ hơn   •   Mô phỏng trên Calibration",
        color="#475B70",
        fontsize=11,
    )
    fig.text(0.032, 0.757, "Phí + tỷ lệ", weight="bold", fontsize=10)
    cm = result["cost_matrix"]
    for j, (ax, key, title) in enumerate(
        zip(
            axes,
            keys,
            ("Tính lại hành động theo kịch bản", "Giữ hành động ở kịch bản cơ sở"),
            strict=True,
        )
    ):
        grid = np.array([row[key] for row in rows]).reshape(9, 3)
        ax.imshow(grid, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        ax.set_title(title, weight="bold", fontsize=12, pad=36)
        ax.set_xticks(range(3), [f"r = {row['r']:.0%}" for row in rows[:3]])
        ax.xaxis.tick_top()
        labels = [f"${row['base']} + {row['margin']:.0%}" for row in rows[::3]]
        ax.set_yticks(range(9), labels if j == 0 else [""] * 9)
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
        for i, row in enumerate(rows):
            y, x = divmod(i, 3)
            value = row[key]
            ax.text(
                x,
                y,
                number(value, 0),
                ha="center",
                va="center",
                weight="bold",
                color="white" if abs(value) > 0.72 * limit else "#0C2535",
            )
            if (
                row["base"] == cm["false_positive_base"]
                and row["margin"] == cm["false_positive_amount_rate"]
                and row["r"] == result["step_up"]["r"]
            ):
                ax.add_patch(
                    Rectangle((x - 0.485, y - 0.46), 0.97, 0.92, lw=2, ec="#EFA632", fill=False)
                )
        for y in (2.5, 5.5):
            ax.axhline(y, color="white", lw=3)
    fig.text(
        0.04,
        0.054,
        "Hàng biểu thị chi phí chặn nhầm gồm phí cố định và tỷ lệ giá trị giao dịch."
        "   •   Khung vàng đánh dấu kịch bản cơ sở.",
        fontsize=10,
        color="#475B70",
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)


def report(result):
    b = result["baseline"]
    cm, su = result["cost_matrix"], result["step_up"]
    grid, bs = result["grid"], result["bootstrap"]
    count = len(grid)
    wins = sum(row["savings"] > 0 for row in grid)
    frozen = sum(row["frozen_savings"] > 0 for row in grid)
    positive = sum(row["low"] > 0 for row in grid)
    costs = b["cost"]
    lines = [
        "# Ngày 12 · Độ nhạy của chi phí xác thực bổ sung",
        "",
        "**STEP_UP là mô phỏng.** IEEE-CIS có nhãn gian lận nhưng không cho biết khách "
        "có hoàn thành xác thực hay giao dịch gian lận có bị ngăn lại. "
        "Các khoản dưới đây tính theo USD với tham số giả định.",
        "",
        f"M4 có chi phí thấp hơn M3 ở **{wins}/{count} kịch bản** khi tính lại hành động "
        f"và **{frozen}/{count} kịch bản** khi giữ nguyên hành động cơ sở. "
        f"Có {positive}/{count} khoảng bootstrap của chênh lệch khi tính lại nằm hoàn toàn trên 0.",
        "",
        "## 1. Cách chọn và chấm hành động",
        "",
        f"Chạy trên {number(result['evaluated_rows'], 0)} giao dịch ngoài mẫu "
        f"của Calibration, gồm {number(result['evaluated_frauds'], 0)} ca gian lận. "
        f"M2 dùng ngưỡng chọn trên {number(result['warmup_rows'], 0)} dòng đầu "
        "riêng cho từng cặp phí và tỷ lệ. M3 dùng ngưỡng theo số tiền. "
        "M4 bổ sung xác thực. Cả ba nhận cùng xác suất Platt của từng giao dịch.",
        "",
        f"Gọi A là số tiền, F = phí cố định + tỷ lệ × A, "
        f"L = {number(cm['false_negative_amount_rate'])} × A là chi phí bỏ lọt. "
        f"Cơ sở dùng phí chặn nhầm {number(cm['false_positive_base'])} USD cộng "
        f"{cm['false_positive_amount_rate']:.0%} số tiền, phí xác thực c = "
        f"{number(su['c_su'])} USD, tỷ lệ ngăn gian lận r = {su['r']:.0%} "
        f"và tỷ lệ bỏ giao dịch hợp lệ a = {su['a']:.0%}.",
        "",
        "| Hành động | Khi quyết định theo xác suất p | Khi chấm giao dịch gian lận "
        "| Khi chấm giao dịch hợp lệ |",
        "| --- | --- | --- | --- |",
        "| APPROVE | p × L | L | 0 |",
        "| BLOCK | (1 − p) × F | 0 | F |",
        "| STEP_UP | c + p × (1 − r) × L + (1 − p) × a × F | c + (1 − r) × L | c + a × F |",
        "",
        "M4 chỉ yêu cầu xác thực khi rẻ hơn cả hai hành động trực tiếp. "
        "Nhãn chỉ được dùng khi chấm các quyết định đã chọn. Chi phí xác thực "
        "là kỳ vọng theo nhãn, không sinh ngẫu nhiên kết quả giả để tính thành tích.",
        "",
        "## 2. Kịch bản cơ sở",
        "",
        f"M2 ở ngưỡng {number(100 * b['threshold_m2'], 4)}% tốn {number(b['m2'])} USD. "
        f"M3 tốn {number(b['m3'])} USD và M4 tốn {number(b['m4'])} USD. "
        f"**M3 trừ M4 bằng {number(b['savings'])} USD**. "
        f"Khoảng bootstrap {bs['confidence']:.0%} từ {number(b['low'])} "
        f"đến {number(b['high'])} USD.",
        "",
        f"M4 duyệt {number(b['approve'], 0)}, chặn {number(b['block'], 0)} và xác thực "
        f"{number(b['step_up'], 0)} giao dịch "
        f"({number(100 * b['step_up'] / result['evaluated_rows'])}%). "
        f"Nhóm xác thực có {number(b['step_up_frauds'], 0)} nhãn gian lận và "
        f"{number(b['step_up_legitimate'], 0)} nhãn hợp lệ.",
        "",
        "| Thành phần chi phí M4 | USD |",
        "| --- | ---: |",
        f"| Bỏ lọt khi duyệt trực tiếp | {number(costs['direct_approve'])} |",
        f"| Chặn nhầm trực tiếp | {number(costs['direct_block'])} |",
        f"| Phí xác thực | {number(costs['fees'])} |",
        f"| Gian lận qua được xác thực, mô phỏng | {number(costs['missed_after_step'])} |",
        f"| Khách hợp lệ bỏ giao dịch, mô phỏng | {number(costs['abandonment'])} |",
        "",
        "| Lượt | Giao dịch | Xác thực | M3 | M4 | M3 − M4 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for f in b["folds"]:
        lines.append(
            f"| {f['fold']} | {number(f['rows'], 0)} | {number(f['step_up'], 0)} "
            f"| {number(f['m3'])} | {number(f['m4'])} | {number(f['savings'])} |"
        )
    lines.extend(["", "## 3. Khi nào kết luận thay đổi?", ""])
    if b["break_even_r"] is not None and 0 <= b["break_even_r"] <= 1:
        lines.append(
            f"Giữ nguyên các giao dịch đã chọn để xác thực và các giả định khác, M4 rẻ hơn "
            f"M3 khi r vượt **{number(100 * b['break_even_r'])}%**. Dưới mốc này M3 rẻ hơn."
        )
    if b["break_even_a"] is not None and 0 <= b["break_even_a"] <= 1:
        lines.append(
            f"Nếu chỉ tăng tỷ lệ khách hợp lệ bỏ giao dịch, hai cách có cùng chi phí "
            f"khi a bằng **{number(100 * b['break_even_a'])}%**."
        )
    if b["break_even_fee"] is not None:
        lines.append(
            f"Nếu chỉ thay phí mỗi lần xác thực, điểm hòa vốn với M3 là "
            f"**{number(b['break_even_fee'])} USD**. Các mốc tính trên nhóm đã chọn, "
            "không dùng để chọn lại tham số."
        )
    lines.extend(
        [
            "",
            "![Chênh lệch chi phí của 27 kịch bản](sensitivity.png)",
            "",
            "## 4. Bảng độ nhạy",
            "",
            "Cột Δ bằng M3 trừ M4 khi cả hai tính lại hành động theo từng kịch bản. "
            "Cột Δ giữ nguyên dùng hành động đã chọn ở kịch bản cơ sở, chỉ thay chi phí "
            "và hiệu quả xác thực khi chấm. Số dương nghĩa là M4 rẻ hơn. "
            "Các giao dịch, điểm Platt, phí xác thực và tỷ lệ khách bỏ cuộc giữ nguyên.",
            "",
            "| Phí | Tỷ lệ | r | Xác thực | M2 | M3 | M4 | Δ | Khoảng bootstrap "
            f"{bs['confidence']:.0%} của Δ | Δ giữ nguyên |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for v in grid:
        lines.append(
            f"| {v['base']} | {v['margin']:.0%} | {v['r']:.0%} | {number(v['step_up'], 0)} "
            f"| {number(v['m2'])} | {number(v['m3'])} | {number(v['m4'])} "
            f"| {number(v['savings'])} | [{number(v['low'])} đến {number(v['high'])}] "
            f"| {number(v['frozen_savings'])} |"
        )
    lines.extend(
        [
            "",
            "## 5. Giới hạn",
            "",
            f"Bootstrap cặp dùng {number(bs['resamples'], 0)} lần lấy mẫu trên {b['blocks']} "
            f"khối {bs['block_seconds'] / 3600:g} giờ với seed {bs['seed']}. Mỗi khoảng áp dụng "
            "riêng cho một kịch bản, giữ cố định mô hình và tham số mô phỏng. "
            "Các kịch bản dùng lại cùng dữ liệu. Số kịch bản có lợi không cho biết xác suất "
            "thành công khi triển khai.",
            "",
            "Platt được chọn theo Brier trên cùng Calibration. Giả định có nhãn của các khối "
            "trước khi học Platt, chưa phản ánh độ trễ nhãn 30 ngày. Chưa đánh giá Test. "
            "Chưa quan sát hiệu quả xác thực, khả năng xử lý hay chi phí thực tế. "
            "Không suy ra số gian lận thực sự đã ngăn từ bảng này.",
            "",
        ]
    )
    return "\n".join(lines)
