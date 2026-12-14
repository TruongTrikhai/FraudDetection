"""Summarize feature availability on Train and Calibration only."""

import polars as pl

from fraud_detection.behavior import AMOUNT_WINDOWS, feature_groups
from fraud_detection.split import KEYS

RATIOS = ("uid_amt_over_mean_30d", "uid_amt_over_max_7d", "product_amt_over_mean_all")


def summarize(features: pl.DataFrame, index: pl.DataFrame) -> dict:
    if not features.select(KEYS).equals(index.select(KEYS)):
        raise ValueError("Features do not match the chronological split")
    numeric = [name for name, dtype in features.schema.items() if dtype.is_float()]
    if not all(features.select(pl.col(numeric).is_finite().all()).row(0)):
        raise ValueError("Non-finite feature value")

    stats = {}
    for part in ("train", "calibration"):
        rows = features.filter(index["split"] == part)
        known = rows.height - int(rows["is_missing_uid"].sum())
        new = int(rows["is_new_uid"].sum())
        stats[part] = {
            "rows": rows.height,
            "uid_missing": rows.height - known,
            "uid_new": new,
            "uid_seen": known - new,
            "uid_return_after_30d": int(
                (rows["time_since_last_txn"] > AMOUNT_WINDOWS["30d"]).sum()
            ),
            "ratios": {name: rows.height - rows[name].null_count() for name in RATIOS},
        }
    return {
        "groups": feature_groups(),
        "amount_windows_seconds": AMOUNT_WINDOWS,
        "product_expanding": True,
        "coverage": stats,
    }


def render_report(summary: dict) -> str:
    groups = summary["groups"]
    lines = [
        "# Ngày 7 · Số tiền so với lịch sử và sản phẩm",
        "",
        f"Đã tạo {summary['feature_count']} đặc trưng cho {summary['rows']:,} giao dịch. "
        "Hai khóa ghép là TransactionDT và TransactionID. Chưa đánh giá mô hình trên Test.",
        "",
        f"- Velocity gồm {len(groups['velocity'])} cột về số lần, tổng tiền và thời gian "
        "từ lần trước.",
        f"- Deviation gồm {len(groups['deviation'])} cột về trung bình, cực đại và tỷ lệ "
        "theo UID hoặc DeviceInfo.",
        f"- Context gồm {len(groups['context'])} cột về ProductCD, khóa mới và khóa thiếu.",
        "",
        "## Trạng thái UID",
        "",
        "| Tập | Tổng dòng | Thiếu UID | UID mới | UID đã gặp | Trong đó trở lại sau >30 ngày |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for part, s in summary["coverage"].items():
        lines.append(
            f"| {part.title()} | {s['rows']:,} | {s['uid_missing']:,} | {s['uid_new']:,} | "
            f"{s['uid_seen']:,} | {s['uid_return_after_30d']:,} |"
        )
    lines += [
        "",
        "## Giao dịch tính được tỷ lệ",
        "",
        "Mẫu số là mốc tham chiếu từ các giao dịch trước giây hiện tại. "
        "Tỷ lệ để trống khi thiếu mốc hoặc mốc bằng 0. Phần trăm tính trên toàn bộ tập.",
        "",
        "| Cột | Train | Calibration |",
        "| --- | ---: | ---: |",
    ]
    for name in RATIOS:
        cells = []
        for part in ("train", "calibration"):
            s = summary["coverage"][part]
            count = s["ratios"][name]
            cells.append(f"{count:,} ({count / s['rows']:.4%})")
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        "UID mới có khóa hợp lệ và chưa xuất hiện ở bất kỳ giây nào trước đó. "
        "Nếu thiếu UID, cờ is_new_uid để trống. Cùng quy tắc áp dụng cho thiết bị.",
        "",
        "Mọi cửa sổ lấy [t − w, t). Trung bình tích lũy ProductCD cũng loại cả giây hiện tại. "
        "Không dùng nhãn để tạo đặc trưng.",
        "",
        f"SHA-256 của `features.parquet` là `{summary['features_sha256']}`.",
        "",
    ]
    return "\n".join(lines)
