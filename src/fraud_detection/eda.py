"""Descriptive checks after chronological assignment. No fitting or threshold selection."""

from math import fsum

import polars as pl

from fraud_detection.split import KEYS, SLICES, validate_split

PROFILES = ("ProductCD", "card4", "DeviceType")
EDA_COLUMNS = [*KEYS, "isFraud", "TransactionAmt", "DeviceInfo", *PROFILES]


def _distribution(values: pl.Series) -> dict:
    """Keep missing values as a category, including a category absent from Train."""
    counts = values.cast(pl.String).value_counts()
    return {key: count / len(values) for key, count in counts.iter_rows()}


def total_variation(reference: dict, current: dict) -> float:
    """Half the L1 distance between probability distributions over the union of categories."""
    return 0.5 * fsum(
        abs(reference.get(key, 0.0) - current.get(key, 0.0))
        for key in reference.keys() | current.keys()
    )


def summarize(data: pl.DataFrame, index: pl.DataFrame, min_frauds: int) -> list[dict]:
    """Audit fixed slices and report descriptive statistics relative to Train."""
    validate_split(index, data.height)
    rows = index.join(
        data.select(EDA_COLUMNS), on=KEYS, how="left", validate="1:1", maintain_order="left"
    )
    labels = rows["isFraud"]
    if labels.null_count() or not labels.is_in([0, 1]).all():
        raise ValueError("All assigned transactions must have a matching binary isFraud label")
    if rows["TransactionAmt"].null_count() or not rows["TransactionAmt"].is_finite().all():
        raise ValueError("TransactionAmt must be present and finite")

    results = []
    baseline = {}
    for name, part in zip(SLICES, rows.partition_by("split", maintain_order=True), strict=True):
        n = part.height
        frauds = int(part["isFraud"].cast(pl.Int64).sum())
        if frauds < min_frauds or n == frauds:
            raise ValueError(
                f"{name}: {frauds} frauds and {n - frauds} legitimate transactions. "
                f"Need at least {min_frauds} frauds and one legitimate transaction."
            )
        distributions = {field: _distribution(part[field]) for field in PROFILES}
        if name == "train":
            baseline = distributions
        amount = part["TransactionAmt"].cast(pl.Float64)
        record = {
            "split": name,
            "rows": n,
            "share": n / data.height,
            "frauds": frauds,
            "fraud_rate": frauds / n,
            "first_second": part["TransactionDT"][0],
            "last_second": part["TransactionDT"][-1],
            "simulated_start": part["simulated_at"][0].isoformat(sep=" "),
            "simulated_end": part["simulated_at"][-1].isoformat(sep=" "),
            "amount_mean": amount.mean(),
            "amount_median": amount.median(),
            "amount_p95": amount.quantile(0.95, interpolation="linear"),
            "device_missing_rate": part["DeviceInfo"].null_count() / n,
            "tv_vs_train": {
                key: total_variation(baseline[key], distributions[key]) for key in PROFILES
            },
        }
        results.append(record)
        for field in ("fraud_rate", "device_missing_rate"):
            record[f"{field}_delta_pp"] = 100 * (record[field] - results[0][field])
    return results


def render_report(summary: dict) -> str:
    """Build the Vietnamese run report from the same data as the JSON artifact."""
    slices = summary["slices"]
    lines = [
        "# Ngày 2 · EDA và chia theo thời gian",
        "",
        "Đã kiểm tra ID duy nhất, đủ dòng và ranh giới thời gian tách biệt. "
        "Giữ tất cả giao dịch cùng giây trong cùng một tập.",
        "",
        "## Quy mô và tỷ lệ gian lận",
        "",
        "| Tập | Giao dịch | Tỷ trọng | Gian lận | Tỷ lệ gian lận | Chênh so với Train (điểm %) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in slices:
        lines.append(
            f"| {s['split']} | {s['rows']:,} | {s['share']:.4%} | {s['frauds']:,} "
            f"| {s['fraud_rate']:.4%} | {s['fraud_rate_delta_pp']:+.4f} |"
        )
    lines += [
        "",
        f"Mỗi tập có ít nhất {summary['min_frauds_per_split']} giao dịch gian lận "
        "và có giao dịch hợp lệ. Đây là kiểm tra số lượng sơ bộ. "
        "Chất lượng hiệu chỉnh xác suất cần được đánh giá riêng.",
        "",
        "## Thời gian giả lập",
        "",
        f"Mốc gốc quy ước là `{summary['simulated_origin']}`. "
        "Cộng số giây TransactionDT vào mốc này. Ngày hiển thị chỉ để minh họa.",
        "",
        "| Tập | Giây đầu | Giây cuối | Bắt đầu giả lập | Kết thúc giả lập |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for s in slices:
        lines.append(
            f"| {s['split']} | {s['first_second']} | {s['last_second']} "
            f"| {s['simulated_start']} | {s['simulated_end']} |"
        )
    lines += [
        "",
        "## Thay đổi phân bố so với Train",
        "",
        "| Tập | Tiền trung bình | Trung vị | P95 | Thiếu DeviceInfo | "
        "TV ProductCD | TV card4 | TV DeviceType |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in slices:
        tv = s["tv_vs_train"]
        lines.append(
            f"| {s['split']} | {s['amount_mean']:.2f} | {s['amount_median']:.2f} "
            f"| {s['amount_p95']:.2f} | {s['device_missing_rate']:.2%} "
            f"| {tv['ProductCD']:.4f} | {tv['card4']:.4f} | {tv['DeviceType']:.4f} |"
        )
    lines += [
        "",
        "TV là một nửa tổng chênh lệch tuyệt đối giữa tỷ trọng từng nhóm và Train. "
        "Giá trị thiếu là một nhóm riêng. TV càng gần 0 thì phân bố càng giống Train.",
        "",
        "Test chỉ xuất hiện trong thống kê mô tả. Chưa huấn luyện, chọn tham số "
        "hoặc đánh giá mô hình trên Test.",
        "",
        "## Kiểm tra tái lập",
        "",
        f"- SHA-256 của `merged.parquet` là `{summary['merged_sha256']}`.",
        f"- SHA-256 của `split_index.parquet` là `{summary['index_sha256']}`.",
        "- Xem `eda.json` để đối chiếu các giá trị chưa làm tròn.",
        "",
    ]
    return "\n".join(lines)
