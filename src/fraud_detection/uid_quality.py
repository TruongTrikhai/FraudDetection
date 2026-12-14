"""Aggregate consistency checks on development data only. Never use them as features."""

import polars as pl

from fraud_detection.uid import UID_FIELDS

CHECK_FIELDS = ("card2", "card3", "card4", "card5", "card6", "addr1", "addr2")
BINS = ((1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, None))


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _profile(frame: pl.DataFrame) -> dict:
    """Count observed values only. Missing information cannot prove consistency."""
    if frame.is_empty():
        raise ValueError("An audit slice has no rows")
    valid = frame.filter(pl.col("uid").is_not_null())
    counts = valid.group_by("uid").agg(
        pl.len().alias("n"),
        *(pl.col(k).count().alias(f"{k}_observed") for k in CHECK_FIELDS),
        *(pl.col(k).drop_nulls().n_unique().alias(k) for k in CHECK_FIELDS),
    )
    sizes = counts["n"]
    repeated = int((sizes >= 2).sum())
    histogram = []
    for start, end in BINS:
        keep = sizes >= start
        if end is not None:
            keep &= sizes <= end
        label = f"{start}+" if end is None else str(start) if start == end else f"{start}–{end}"
        histogram.append(
            {"bin": label, "uids": int(keep.sum()), "transactions": int(sizes.filter(keep).sum())}
        )

    fields = {}
    for key in CHECK_FIELDS:
        comparable = int((counts[f"{key}_observed"] >= 2).sum())
        conflicts = int((counts[key] > 1).sum())
        fields[key] = {
            "comparable": comparable,
            "conflicts": conflicts,
            "share_of_uids": ratio(conflicts, counts.height),
            "share_of_comparable": ratio(conflicts, comparable),
        }
    # addr1 is part of the UID. Constancy there is an invariant, not independent evidence.
    if fields["addr1"]["conflicts"]:
        raise ValueError("A UID maps to multiple addr1 values")
    independent = [key for key in CHECK_FIELDS if key != "addr1"]
    any_conflict = counts.select(pl.any_horizontal(pl.col(independent) > 1)).to_series()
    flagged = int(any_conflict.sum())
    return {
        "transactions": frame.height,
        "linked": valid.height,
        "coverage": valid.height / frame.height,
        "missing_by_field": {
            key: frame[key].cast(pl.Float64).fill_nan(None).null_count() for key in UID_FIELDS
        },
        "uids": counts.height,
        "repeated_uids": repeated,
        "quantiles": {
            f"p{q}": sizes.quantile(q / 100, interpolation="nearest") for q in (50, 90, 95, 99)
        },
        "max_transactions": sizes.max(),
        "histogram": histogram,
        "fields": fields,
        "conflicting_uids": flagged,
        "conflict_rate": ratio(flagged, counts.height),
        "conflict_rate_repeated": ratio(flagged, repeated),
        "transactions_in_conflicting_uids": int(sizes.filter(any_conflict).sum()),
    }


def audit_uids(frame: pl.DataFrame) -> dict:
    """Measure Train and Calibration separately and pooled, without inspecting Test groups."""
    development = frame.filter(pl.col("split").is_in(["train", "calibration"])).fill_nan(None)
    train = development.filter(pl.col("split") == "train")
    calibration = development.filter(pl.col("split") == "calibration")
    seen = calibration.join(train.select("uid").drop_nulls(), on="uid", how="semi")
    return {
        "train": _profile(train),
        "calibration": _profile(calibration),
        "development": _profile(development),
        "calibration_transactions_seen_in_train": seen.height,
    }


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.2%}"


def render_report(summary: dict) -> str:
    combined = summary["development"]
    lines = [
        "# Ngày 3 · Chất lượng UID",
        "",
        "UID ghép card1, addr1 và (TransactionDT // 86400 − D1). "
        "Thiếu thành phần nào thì để trống UID. Chỉ đo trên Train và Calibration.",
        "",
        "| Tập | Giao dịch | Có UID | Độ phủ | UID riêng biệt | UID lặp | "
        "UID có nhiều giá trị | Tỷ lệ trên UID lặp |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("train", "Train"), ("calibration", "Calibration"), ("development", "Gộp")):
        s = summary[key]
        lines.append(
            f"| {label} | {s['transactions']:,} | {s['linked']:,} | {percent(s['coverage'])} | "
            f"{s['uids']:,} | {s['repeated_uids']:,} | {s['conflicting_uids']:,} | "
            f"{percent(s['conflict_rate_repeated'])} |"
        )
    seen = summary["calibration_transactions_seen_in_train"]
    lines += [
        "",
        f"Có {seen:,} giao dịch Calibration dùng UID đã xuất hiện trong Train. "
        "Dòng gộp tính lại trên toàn bộ hai tập nên UID xuất hiện ở cả hai chỉ được đếm một lần.",
        "",
        "## Phân phối số giao dịch trên mỗi UID ở hai tập gộp",
        "",
        "| Giao dịch mỗi UID | Số UID | Tỷ trọng UID | Số giao dịch |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in combined["histogram"]:
        share = percent(ratio(row["uids"], combined["uids"]))
        lines.append(f"| {row['bin']} | {row['uids']:,} | {share} | {row['transactions']:,} |")
    lines += [
        "",
        "## Mức nhất quán của thông tin thẻ và địa chỉ",
        "",
        "Một UID có thể so sánh trên một cột nếu có ít nhất hai giá trị quan sát được, "
        "kể cả khi chúng giống nhau. Bỏ qua giá trị thiếu. Dấu — chỉ mẫu số bằng 0.",
        "",
        "| Cột | UID so sánh được | UID có nhiều giá trị | Trên mọi UID | Trên UID so sánh được |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, stats in combined["fields"].items():
        lines.append(
            f"| {key} | {stats['comparable']:,} | {stats['conflicts']:,} | "
            f"{percent(stats['share_of_uids'])} | {percent(stats['share_of_comparable'])} |"
        )
    missing = combined["transactions"] - combined["linked"]
    lines += [
        "",
        "## Giới hạn",
        "",
        f"Có {missing:,} giao dịch thiếu thành phần tạo UID. "
        f"Trong số giao dịch có UID, {combined['transactions_in_conflicting_uids']:,} "
        "giao dịch thuộc các UID có thông tin thay đổi.",
        "",
        f"Có {combined['conflicting_uids']:,} UID mang nhiều giá trị ở ít nhất một cột "
        f"ngoài khóa, chiếm {percent(combined['conflict_rate'])} số UID. "
        "Một UID chỉ được đếm một lần dù nhiều cột thay đổi. "
        "addr1 nằm sẵn trong khóa nên sự nhất quán của cột đó là tất yếu.",
        "",
        "UID là khóa tạm để nhóm lịch sử. Dữ liệu không có định danh khách hàng chuẩn để "
        "xác nhận hai giao dịch thuộc cùng người. Không gộp các giao dịch thiếu UID. "
        "Không đưa thống kê tính trên cả giai đoạn vào đặc trưng dự đoán.",
        "",
        f"SHA-256 của `uid_index.parquet` là `{summary['uid_sha256']}`.",
        "",
    ]
    return "\n".join(lines)
