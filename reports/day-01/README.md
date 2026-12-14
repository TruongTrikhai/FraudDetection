# Ngày 1 · Khung dự án và nạp dữ liệu

**Ngày thực hiện 14/12/2026** · [Trang dự án](../../README.md) · [Hướng dẫn Kaggle](../../notebooks/README.md)

| Phần | Trạng thái | Bằng chứng |
| --- | --- | --- |
| Khung dự án | Đạt trên máy cá nhân | [Cài đặt và pre-commit](#khung-dự-án) |
| Cấu hình | Đạt kiểm thử | [Giả định và kiểm tra đầu vào](#cấu-hình-thí-nghiệm) |
| CI | [![Python CI](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml) | [Quy trình kiểm tra](#github-actions) |
| Ghép dữ liệu | Đạt trên dữ liệu giả lập | [Kiểu dữ liệu và kiểm tra Parquet](#ghép-dữ-liệu-và-ghi-parquet) |
| Notebook | Đã thử bằng Jupyter trên máy. Chờ chạy trên Kaggle | [Kết quả và điều kiện hoàn thành](#notebook-kaggle) |

## Khung dự án

**Đã kiểm tra trên máy cá nhân.** Đã khởi tạo Git trên nhánh `main`, tạo gói Python trong [src/fraud_detection](../../src/fraud_detection), dành thư mục `app/` cho dịch vụ sau này. Git bỏ qua dữ liệu, thông tin đăng nhập, môi trường Python và đầu ra mô hình.

[pyproject.toml](../../pyproject.toml) khai báo thư viện và quy tắc Ruff, pytest. [uv.lock](../../uv.lock) khóa phiên bản. [pre-commit](../../.pre-commit-config.yaml) kiểm tra mã Python và notebook trước mỗi commit.

Sau khi cài uv, chạy từ thư mục gốc.

```powershell
uv sync --locked
uv run --locked python -c "import fraud_detection, polars, yaml"
uv run --locked pre-commit install
uv run --locked pre-commit run --all-files
```

Đã đồng bộ môi trường từ tệp khóa, nhập được các thư viện, cài hook Git và chạy thử thành công cả kiểm tra mã lẫn định dạng.

## Cấu hình thí nghiệm

**Đã kiểm tra trên máy cá nhân.** [config.yaml](../../config.yaml) lưu tỷ lệ Train, Calibration, Test và độ trễ nhãn theo kế hoạch. Seed mặc định được chọn là `42`. Chưa thực hiện chia dữ liệu.

Với giá trị giao dịch `A`, giả định chi phí bỏ sót là `A`, chi phí chặn nhầm là `5 + 0.15 × A` và chi phí dự đoán đúng bằng không. Đây là giả định của dự án. Các tham số mô phỏng xác minh bổ sung sẽ được đặt khi triển khai bước đó.

[Bộ đọc cấu hình](../../src/fraud_detection/config.py) kiểm tra dữ liệu trước khi chạy. Lệnh `uv run --locked pytest -q tests/test_config.py` đã đạt. Kiểm thử bao gồm tỷ lệ sai tổng, tập rỗng, độ trễ âm, chi phí thiếu, âm, không hữu hạn hoặc sai kiểu.

## GitHub Actions

**Đã chạy các lệnh kiểm tra trên Windows.** [Workflow](../../.github/workflows/ci.yml) chạy trên Ubuntu khi có push hoặc pull request. Bộ kiểm thử tự tạo dữ liệu, nên CI không cần tài khoản Kaggle.

Đã đọc được cấu hình YAML và chạy thành công các lệnh tương ứng ở máy cá nhân.

```powershell
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

Biểu tượng CI ở đầu báo cáo hiển thị trạng thái hiện tại của nhánh `main`. Xem [lịch sử chạy](https://github.com/TruongTrikhai/FraudDetection/actions/workflows/ci.yml) để đối chiếu tác vụ `check` với commit cụ thể.

## Ghép dữ liệu và ghi Parquet

**Đã kiểm tra bằng dữ liệu giả lập.** [Mã nạp dữ liệu](../../src/fraud_detection/ingest.py) chỉ đọc `train_transaction.csv` và `train_identity.csv`. Phép nối trái theo `TransactionID` giữ nguyên thứ tự và số giao dịch. Giao dịch thiếu định danh vẫn được giữ với giá trị null. Khóa trùng hoặc rỗng, nhãn sai và số tiền không hợp lệ đều khiến lệnh dừng.

| Nhóm cột | Kiểu lưu | Lý do |
| --- | --- | --- |
| `TransactionID`, `TransactionDT` | Int64 | Giữ chính xác khóa và thời điểm |
| `isFraud` | UInt8 | Nhãn nhị phân |
| Các cột chữ như `ProductCD`, `DeviceInfo` | Categorical | Mã hóa riêng theo từng cột |
| Số tiền và đặc trưng số còn lại | Float32 | Giảm bộ nhớ khi nạp bảng rộng |

[Kiểm thử](../../tests/test_ingest.py) chạy bằng `uv run --locked pytest -q tests/test_ingest.py`. Đã kiểm tra việc đọc lại Parquet và so sánh từng byte giữa các tiến trình. Một lần thử bổ sung với dữ liệu giả lập trải qua nhiều nhóm dòng cũng cho cùng SHA-256 khi thay đổi số luồng Polars. Nếu mã băm không khớp, lệnh dừng và giữ nguyên tệp trước đó.

Nếu có hai CSV trong `data/raw/`, có thể tự kiểm tra trên PowerShell.

```powershell
uv run --locked python -m fraud_detection.ingest
$hash = (Get-FileHash -Algorithm SHA256 data/interim/merged.parquet).Hash.ToLowerInvariant()
uv run --locked python -m fraud_detection.ingest --expected-sha256 $hash
```

Chưa xác nhận đầu ra trên dữ liệu thi thật. Bước này chưa chia theo thời gian, chưa huấn luyện hay đánh giá mô hình.

## Notebook Kaggle

**Đã chạy hết các ô bằng Jupyter trên máy cá nhân.** Lần thử dùng bản sao Git cục bộ, hai CSV giả lập và thư mục đầu ra tạm. [Notebook](../../notebooks/00_setup.ipynb) tạo được môi trường riêng, ghi Parquet trùng khớp với kết quả dòng lệnh và lưu đầy đủ cấu hình, mã băm, mã commit cùng phiên bản thư viện.

Lần chạy thử đầu tiên tạo `requirements.lock` rỗng vì Jupyter có môi trường Python riêng. Đã sửa lệnh lấy phiên bản để chỉ rõ `.venv` của dự án, thêm kiểm tra Polars và PyYAML, rồi chạy lại thành công.

**Điều kiện chuyển sang Ngày 2** gồm CI thành công và một lần [xác minh trên Kaggle](../../notebooks/README.md) với dữ liệu IEEE-CIS thật. Cần lưu mã commit và SHA-256 của lần chạy đó. Hiện còn thiếu kết quả từ Kaggle.
