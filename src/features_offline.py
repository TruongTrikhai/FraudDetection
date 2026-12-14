"""Build or verify the Day 6 feature table for every transaction without reading labels."""

import argparse
import json
import tempfile
from pathlib import Path

import polars as pl

from fraud_detection.config import load_config
from fraud_detection.day02 import ensure_merged, ensure_split, sha256
from fraud_detection.features_offline import ENTITIES, WINDOWS, velocity_features
from fraud_detection.split import KEYS
from fraud_detection.uid import UID_FIELDS, with_uid


def coverage(features: pl.DataFrame, index: pl.DataFrame) -> dict:
    """Describe only development slices, after checking exact row alignment."""
    if not features.select(KEYS).equals(index.select(KEYS)):
        raise ValueError("Features do not match the chronological split")
    result = {}
    for part in ("train", "calibration"):
        rows = features.filter(index["split"] == part)
        stats = {"rows": rows.height}
        for key, prefix, gap in ENTITIES:
            counts = {w: rows[f"{prefix}_txn_count_{w}"] for w in WINDOWS}
            stats[key] = {
                "known": rows.height - counts["1h"].null_count(),
                "ever_seen": rows.height - rows[gap].null_count(),
                "with_history": {w: int((c > 0).sum()) for w, c in counts.items()},
            }
        result[part] = stats
    return result


def render_report(summary: dict) -> str:
    lines = [
        "# Ngày 6 · Lịch sử theo UID và DeviceInfo",
        "",
        f"Đã tạo {summary['feature_count']} đặc trưng cho {summary['rows']:,} giao dịch. "
        "Mỗi dòng có hai khóa TransactionDT và TransactionID. "
        "Không dùng nhãn để tạo đặc trưng. Chưa đánh giá mô hình trên Test.",
        "",
        "## Số giao dịch có lịch sử",
        "",
        "Mỗi cửa sổ tính số dòng có ít nhất một giao dịch cùng khóa trong [t − w, t). "
        "Cột cuối xét toàn bộ thời gian trước t. Lịch sử nối tiếp qua ranh giới phân tập.",
        "",
        "| Tập | Khóa | Tổng dòng | Có khóa | 1 giờ | 6 giờ | 24 giờ | 7 ngày | Từng gặp |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for part, stats in summary["coverage"].items():
        for key, _, _ in ENTITIES:
            entity = stats[key]
            counts = " | ".join(f"{entity['with_history'][w]:,}" for w in WINDOWS)
            lines.append(
                f"| {part.title()} | {key} | {stats['rows']:,} | {entity['known']:,} | "
                f"{counts} | {entity['ever_seen']:,} |"
            )
    lines += [
        "",
        "## Quy tắc áp dụng",
        "",
        "- UID và DeviceInfo có lịch sử riêng. Các giao dịch cùng giây không thấy nhau.",
        "- Thiếu khóa thì đặc trưng của khóa đó là null. Có khóa nhưng cửa sổ trống "
        "thì số lần và tổng tiền bằng 0.",
        "- Thời gian từ lần gần nhất tính bằng giây, không giới hạn 7 ngày. "
        "Chưa từng gặp khóa thì giá trị là null.",
        "- DeviceInfo là chuỗi mô tả, có thể trùng giữa nhiều thiết bị.",
        "",
        f"SHA-256 của `velocity.parquet` là `{summary['velocity_sha256']}`.",
        "",
    ]
    return "\n".join(lines)


def reproduce(
    config: dict, data_dir: Path, input_dir: Path, report_dir: Path, *, verify_only: bool
) -> dict:
    split_path = data_dir / "split_index.parquet"
    uid_path = data_dir / "uid_index.parquet"
    output = data_dir / "velocity.parquet"
    digest_file = output.with_suffix(".parquet.sha256")
    metadata = report_dir / "velocity.json"
    if verify_only:
        for path in (
            data_dir / "merged.parquet",
            split_path,
            uid_path,
            output,
            digest_file,
            metadata,
        ):
            if not path.is_file():
                raise FileNotFoundError(path)

    merged = ensure_merged(config, data_dir, input_dir)
    fields = [*KEYS, *UID_FIELDS, "TransactionAmt", "DeviceInfo"]
    data = with_uid(pl.read_parquet(merged, columns=fields)).sort(KEYS)
    index = ensure_split(config, data.select(KEYS), data_dir)
    uid_index = data.select(*KEYS, "uid").rechunk()
    if uid_path.exists():
        if not pl.read_parquet(uid_path).equals(uid_index):
            raise ValueError("Saved UID index differs from the row-local Day 3 rule")
    else:
        uid_index.write_parquet(uid_path, compression="zstd", row_group_size=65_536)

    features = velocity_features(data).rechunk()
    stats = coverage(features, index)
    if not verify_only:
        # Publish a complete Parquet only after validating its contents.
        with tempfile.TemporaryDirectory(dir=data_dir) as staging:
            temp = Path(staging) / output.name
            features.write_parquet(temp, compression="zstd", row_group_size=65_536)
            if not pl.read_parquet(temp).equals(features):
                raise ValueError("Velocity Parquet round trip failed")
            temp.replace(output)
    digest = sha256(output)
    summary = {
        "rows": features.height,
        "feature_count": features.width - len(KEYS),
        "columns": {name: str(dtype) for name, dtype in features.schema.items()},
        "windows_seconds": WINDOWS,
        "closed": "left",
        "coverage": stats,
        "merged_sha256": config["merged_sha256"],
        "index_sha256": sha256(split_path),
        "uid_sha256": sha256(uid_path),
        "velocity_sha256": digest,
    }
    if verify_only:
        if digest_file.read_text(encoding="utf-8").strip() != f"{digest}  {output.name}":
            raise ValueError("Velocity SHA-256 mismatch")
        if json.loads(metadata.read_text(encoding="utf-8")) != summary:
            raise ValueError("Velocity metadata mismatch")
        saved = pl.read_parquet(output)
        if saved.schema != features.schema or not saved.equals(features):
            raise ValueError("Saved features differ from recomputed history")
    else:
        report_dir.mkdir(exist_ok=True, parents=True)
        for path, field in (
            (output, "velocity_sha256"),
            (uid_path, "uid_sha256"),
            (split_path, "index_sha256"),
        ):
            path.with_suffix(".parquet.sha256").write_text(
                f"{summary[field]}  {path.name}\n", encoding="utf-8", newline="\n"
            )
        metadata.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
        (report_dir / "README.md").write_text(
            render_report(summary), encoding="utf-8", newline="\n"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/day-06"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = reproduce(
        load_config(args.config),
        args.data_dir,
        args.input_dir,
        args.report_dir,
        verify_only=args.verify_only,
    )
    print(render_report(result))


if __name__ == "__main__":
    main()
