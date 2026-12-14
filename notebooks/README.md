# Chạy riêng trên Kaggle

[00_setup.ipynb](00_setup.ipynb) tạo bảng giao dịch đã ghép cho Ngày 1. Notebook lấy mã từ [TruongTrikhai/FraudDetection](https://github.com/TruongTrikhai/FraudDetection) và tạo môi trường riêng theo `uv.lock`. Các bước dưới đây chỉ cần thực hiện trong phiên Kaggle có quyền truy cập dữ liệu cuộc thi.

## Chuẩn bị

1. Đăng nhập và truy cập [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data). Xem và chấp nhận điều khoản cuộc thi nếu bạn đồng ý.
2. Tạo notebook riêng tư, nhập [tệp 00_setup.ipynb](https://raw.githubusercontent.com/TruongTrikhai/FraudDetection/main/notebooks/00_setup.ipynb), bật Internet rồi thêm dữ liệu cuộc thi bằng **Add Data**.
3. Kiểm tra biến `INPUT` ở ô mã đầu tiên. Thư mục này phải chứa trực tiếp `train_transaction.csv` và `train_identity.csv`. Nếu đường dẫn tự nhận khác với thư mục hiển thị trong Kaggle, sửa `INPUT` theo đường dẫn thật.

## Chạy và kiểm tra

Giữ `VERIFY = True` và chọn **Save Version → Save & Run All**. Notebook ghi lại mã commit đã dùng, tạo Parquet và chạy lại trong tiến trình mới. Nếu hai mã SHA-256 trùng nhau, ô cuối in thông báo xác nhận. Khi gặp lỗi mã băm, giữ lại log và kiểm tra phiên bản mã cùng dữ liệu đầu vào trước khi chạy tiếp.

| Tệp trong `/kaggle/working/` | Công dụng |
| --- | --- |
| `data/interim/merged.parquet` | Bảng đầu vào cho bước chia dữ liệu theo thời gian |
| `data/interim/merged.parquet.sha256` | Kiểm tra tệp khi tải xuống hoặc so sánh giữa các phiên |
| `commit.txt` | Mã Git chính xác của lần chạy |
| `requirements.lock` | Phiên bản thư viện trong môi trường xử lý |
| `config.yaml` | Cấu hình đi kèm đầu ra |

Để tái lập trong phiên mới, đặt `REVISION` bằng nội dung `commit.txt` của lần trước, chạy với cùng dữ liệu và so sánh hai tệp `.sha256`. Mặc định `main` lấy phiên bản mới nhất khi chạy.

Giữ Output ở chế độ riêng tư. Nếu tải về máy, đặt Parquet cùng tệp mã băm vào `data/interim/`, các tệp còn lại vào `artifacts/`. Tránh ghi đè cấu hình gốc của dự án.

[Báo cáo Ngày 1](../reports/day-01/README.md) · [Trang dự án](../README.md)
