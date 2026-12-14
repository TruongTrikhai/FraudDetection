# Fraud Detection · Cost-Sensitive, Kaggle + Local

[![Python CI](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml)

Dự án phát hiện gian lận trên giao dịch IEEE-CIS. Mục tiêu là so sánh chi phí bỏ sót gian lận và chặn nhầm giao dịch hợp lệ. **Ngày 2** đã chia dữ liệu theo thời gian và kiểm tra thay đổi phân bố giữa các tập.

## Tiến độ

| Phần | Báo cáo | Trạng thái |
| --- | --- | --- |
| Ngày 1 | [Khung dự án, cấu hình, CI, ghép dữ liệu và notebook](reports/day-01/README.md) | CI đạt. Đã kiểm tra SHA-256 trên Kaggle và bản tải về |
| Ngày 2 | [Phân tập theo thời gian và EDA](reports/day-02/README.md) | Đúng 70/10/20, không chồng lấn. Calibration có 2.061 ca gian lận |

Mỗi ngày có một báo cáo tại `reports/day-XX/README.md`. Mỗi phần được cập nhật ngay khi hoàn thành, kèm tệp đã tạo, cách kiểm tra, kết quả và việc còn chờ.

## Luồng dữ liệu

[Notebook Kaggle](notebooks/00_setup.ipynb) gọi [mã xử lý bằng Polars](src/fraud_detection/ingest.py) để ghép `train_transaction.csv` với `train_identity.csv` theo `TransactionID`. Mỗi giao dịch được giữ lại kể cả khi thiếu thông tin định danh. Đầu ra là `data/interim/merged.parquet` và mã SHA-256 để so sánh giữa các lần chạy.

[Notebook Ngày 2](notebooks/01_eda_oot_split.ipynb) chạy `make reproduce` để tạo `data/interim/split_index.parquet` và báo cáo EDA, sau đó vẽ biểu đồ. Các giao dịch cùng giây luôn thuộc cùng một tập. Mốc ngày trên báo cáo là thời gian giả lập.

Xem [hướng dẫn chạy riêng trên Kaggle](notebooks/README.md) để thêm dữ liệu cuộc thi, chạy lại và lưu Output. GitHub chỉ nhận mã nguồn, cấu hình và tài liệu. Không đưa dữ liệu thi hoặc tệp Parquet lên repo.

## Chạy trên máy cá nhân

Dùng Python 3.12 và uv. Kiểm thử tự tạo dữ liệu giả lập nên có thể chạy ngay sau khi clone dự án. Trong PowerShell, nếu chưa cài uv, có thể cài riêng vào thư mục dự án.

```powershell
python -m pip install --target .tools uv==0.13.15
$env:Path = "$PWD\.tools\bin;$env:Path"
```

Nếu đã có `.tools/bin/uv.exe`, chỉ cần chạy lại dòng thêm đường dẫn khi mở phiên PowerShell mới. Từ thư mục gốc, chạy các lệnh sau.

```powershell
uv sync --locked
uv run --locked pre-commit install
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

Nếu đã có Parquet Ngày 1 trong `data/interim/` hoặc hai CSV huấn luyện trong `data/raw/`, chạy `uv run --locked make reproduce`. Trên Windows có MinGW, dùng `uv run --locked mingw32-make reproduce`. Xem kết quả trong `artifacts/day-02/README.md`. Lệnh hiện tái lập đến hết Ngày 2.

## Cấu trúc dự án

| Đường dẫn | Nội dung |
| --- | --- |
| [config.yaml](config.yaml) | Seed, tỷ lệ chia theo thời gian, chi phí và độ trễ nhãn |
| [src/fraud_detection/](src/fraud_detection/) | Mã dùng chung giữa máy cá nhân và Kaggle |
| [tests/](tests/) | Kiểm thử cấu hình, phép ghép, phân tập, EDA và khả năng tái lập |
| [notebooks/](notebooks/) | Notebook điều phối và hướng dẫn Kaggle |
| [reports/](reports/) | Báo cáo theo ngày và từng phần |
| `data/`, `artifacts/` | Dữ liệu và tệp kết quả lưu riêng |
| `app/` | Dành cho giai đoạn triển khai dịch vụ |

## Quy ước đánh giá

Chỉ dùng Train và Calibration để chọn tham số. Tập Test theo thời gian được giữ riêng cho lần đánh giá cuối ở Ngày 13. Chỉ công bố số đo mô hình sau khi tái lập bằng `make reproduce`. Hiện chưa có kết quả mô hình.
