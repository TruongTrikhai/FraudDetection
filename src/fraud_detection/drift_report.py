"""Publish only weekly aggregates. The HTML works offline without a web server."""

import json
from pathlib import Path


def summary_markdown(report: dict) -> str:
    features = report["features"]
    triggered = [f for f in features if any(w["alert"] for w in f["weeks"])]
    repeated = [f["name"] for f in triggered if all(w["alert"] for w in f["weeks"])]
    lines = [
        "# Ngày 19 · Theo dõi thay đổi phân phối đầu vào",
        "",
        "[Báo cáo tương tác](drift.html) · [Số liệu tổng hợp](drift.json)",
        "",
        f"Train gồm {report['reference_rows']} giao dịch. "
        f"Calibration gồm {report['calibration_rows']} giao dịch. "
        f"Trong {len(features)} cột có {len(triggered)} cột vượt ngưỡng "
        f"PSI > {report['threshold']} ít nhất một lần.",
        "",
        "| Tuần | Từ | Đến trước | Giao dịch | Cảnh báo | PSI cao nhất |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for i, week in enumerate(report["weeks"]):
        peak = max(features, key=lambda f: f["weeks"][i]["psi"])
        label = f"{i + 1}" + (" (chưa đủ tuần)" if week["partial"] else "")
        lines.append(
            f"| {label} | {week['start']} | {week['end_exclusive']} | {week['rows']} "
            f"| {week['alerts']} | {peak['name']} ({peak['weeks'][i]['psi']:.5f}) |"
        )
    lines.extend(
        [
            "",
            "Cột vượt ngưỡng trong mọi khoảng gồm " + (", ".join(repeated) or "0 cột") + ".",
            "",
            "Ngày giờ là giả lập. Mỗi tuần đều so với Train. W1 chỉ dùng các giá trị số "
            "quan sát được. Cảnh báo thay đổi đầu vào không xác nhận hiệu năng mô hình suy giảm.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_reports(report: dict, directory: Path) -> None:
    template = Path(__file__).with_name("drift.html").read_text(encoding="utf-8")
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # An input column name containing </script> must not close the data block.
    html = template.replace("__DRIFT_DATA__", payload.replace("<", r"\u003c"))
    for name, contents in {
        "drift.json": payload + "\n",
        "drift.html": html,
        "README.md": summary_markdown(report),
    }.items():
        (directory / name).write_text(contents, encoding="utf-8", newline="\n")
