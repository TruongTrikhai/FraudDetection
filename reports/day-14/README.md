# Ngày 14 · Lịch sử giao dịch trên Redis

[Trang dự án](../../README.md) · [Cửa sổ Ngày 6](../day-06/README.md) · [Danh mục đặc trưng Ngày 7](../day-07/README.md)

## Phần 1 · Chạy Redis trên máy

[Dịch vụ Redis](../../docker-compose.yml) của dự án `fraud-detection` chỉ mở cổng cho máy local. Docker Compose dùng volume `redis-data` và ghi nhật ký AOF mỗi giây. Lần kiểm tra trên máy dùng Redis 7.4.12 và thư viện Python redis 6.4.0. Container báo `healthy`, lệnh PING trả `PONG` và Python kết nối thành công.

```powershell
uv sync --locked
docker compose up -d --wait redis
docker compose ps
docker compose exec -T redis redis-cli PING
```

Cổng mặc định là `127.0.0.1:6379`. Nếu cần đổi cổng, đặt `$env:FRAUD_REDIS_PORT = "6380"` trong PowerShell trước khi chạy Compose và ứng dụng. Dừng bằng `docker compose stop redis` để giữ lại dữ liệu.

## Phần 2 · Tính đặc trưng trước khi ghi giao dịch

[FeatureStore](../../app/feature_store.py) dùng một [lệnh Lua](../../app/feature_store.lua) cho mỗi giao dịch. Redis đọc lịch sử theo UID, thiết bị và sản phẩm, tính các thống kê rồi ghi dữ liệu mới. Yêu cầu khác không thể chen vào giữa hai bước. Các tỷ lệ và cờ thiếu dữ liệu dùng lại [công thức của Ngày 7](../../src/fraud_detection/behavior.py).

| Lịch sử | Cách lưu và truy vấn |
| --- | --- |
| UID và thiết bị | Mỗi giá trị có một Sorted Set. Điểm là giây giao dịch. Mỗi phần tử giữ số thứ tự và tổng tiền trước giao dịch để tính số lượng và tổng bằng phép trừ. Một Sorted Set phụ giữ các cực đại còn có thể được chọn. |
| Sản phẩm | Tính số lượng và trung bình cho từng cửa sổ. Giữ riêng số lượng và tổng tích lũy từ đầu lịch sử cho các cột `all`. |
| Thời gian | Đọc `[t − W, t)` cho 1 giờ, 6 giờ, 24 giờ, 7 ngày và 30 ngày theo từng loại đặc trưng. Mọi giao dịch tại giây `t` thấy cùng lịch sử trước giây đó. Giây sau thấy đủ từng giao dịch. |
| Thời hạn | Xóa phần tử cũ hơn 30 ngày theo thời gian giao dịch. Lịch sử cửa sổ có TTL 31 ngày kể từ lần ghi gần nhất theo đồng hồ Redis. Mốc xuất hiện cuối và tổng tích lũy theo sản phẩm được giữ lâu dài. |

Với UID mới, số lượng và tổng tiền bằng 0, thời gian từ lần trước và các tỷ lệ chưa có tham chiếu là `null`. Với UID thiếu hoặc chỉ chứa khoảng trắng, các thống kê UID và `is_new_uid` là `null`, còn `is_missing_uid` bằng 1. Các thiết bị hoặc sản phẩm có giá trị hợp lệ vẫn được cập nhật độc lập.

`process()` nhận `TransactionID`, `TransactionDT` theo giây và `TransactionAmt`. Truyền thêm `DeviceInfo`, `ProductCD` và `uid` nếu có. Khi thiếu cột `uid`, chương trình dùng [quy tắc Ngày 3](../../src/fraud_detection/uid.py) với `card1`, `addr1`, `D1`. Nhãn không tham gia tính toán. Phương thức trả về 58 đặc trưng hành vi. `process_batch()` trả thêm hai khóa và sắp theo giây rồi đến mã giao dịch.

### Điều kiện vận hành

- Gửi dữ liệu theo thời gian tăng dần hoặc cùng giây cho từng UID, thiết bị và sản phẩm. Redis từ chối giao dịch đến muộn (`OUT_OF_ORDER`) và mã giao dịch trùng trong 31 ngày (`DUPLICATE_TRANSACTION`).
- Nếu lịch sử đã hết TTL nhưng lần ghi trước vẫn thuộc cửa sổ theo thời gian giao dịch, Redis báo `HISTORY_EXPIRED`. Cần nạp lại lịch sử trước khi tiếp tục.
- Từng giao dịch là một thao tác nguyên tử. Nếu một dòng lỗi, các dòng khác đã gửi trong cùng lô vẫn có thể được ghi. Không gửi lại toàn bộ lô mà chưa đối soát.
- Dung lượng lưu mốc xuất hiện cuối tăng theo số khóa khác nhau. Cần tính phần này khi dự trù bộ nhớ. Môi trường hiện tại dùng một Redis cục bộ.

## Phần 3 · Kiểm thử trên Redis thật

[Bộ kiểm thử Ngày 14](../../tests/test_feature_store.py) dùng dữ liệu giả lập. [GitHub Actions](../../.github/workflows/ci.yml) khởi động Redis qua Compose và yêu cầu kết nối thành công. Trên máy cá nhân, chạy sau bước khởi động ở Phần 1.

```powershell
$env:FRAUD_REDIS_REQUIRED = "1"
uv run --locked pytest -q tests/test_feature_store.py -W error
uv run --locked pytest -q -W error
```

Ngày 15/12/2026, cả 13 kiểm thử mới và toàn bộ 217 kiểm thử dự án đều đạt trên máy cá nhân. Ruff kiểm tra mã và định dạng thành công.

| Tình huống | Kết quả |
| --- | --- |
| Giao dịch sát biên và trùng giây | Giữ mọi giao dịch ở biên trái và loại toàn bộ giây hiện tại trên cả năm cửa sổ. |
| UID thiếu, mới, quay lại và số tiền bằng 0 | Khớp Polars, kể cả tỷ lệ có mẫu số bằng 0 và UID tạo từ dữ liệu thô qua nhiều lô. |
| Hết TTL | Sau 31 ngày vẫn tính được khoảng cách từ lần trước và trung bình tích lũy của sản phẩm. Phát hiện lịch sử bị mất trong cửa sổ còn hiệu lực. |
| Gửi đồng thời | 12 giao dịch cùng giây đều thấy đúng lịch sử cũ. Trong 6 yêu cầu trùng mã chỉ có 1 yêu cầu được ghi. |
| Dữ liệu sai hoặc đến muộn | Từ chối đầu vào không hợp lệ. Khi thời gian của sản phẩm đi lùi, lịch sử UID và thiết bị vẫn nguyên vẹn. |

## Phần 4 · Đối chiếu trên Train

[Chương trình đối chiếu](../../app/day14.py) đọc 4.096 giao dịch đầu theo thời gian từ `merged.parquet`, kiểm tra từng khóa với `split_index.parquet` và yêu cầu tất cả thuộc Train. Máy hiện tại từ chối đọc `features.parquet`, nên chương trình tính lại mốc đối chiếu bằng hàm `behavior_features(with_uid(events))` của Ngày 7. Redis nhận cùng các trường thô, tự tạo UID và xử lý lần lượt từ lịch sử rỗng. Hai phía đều không dùng nhãn.

```powershell
uv run --locked mingw32-make reproduce-day14
```

Với GNU Make trên Linux dùng `uv run --locked make reproduce-day14`. Báo cáo tổng hợp được ghi vào `artifacts/day-14/README.md`. Mỗi lần chạy dùng một vùng khóa Redis riêng và dọn các khóa đó khi kết thúc.

| Kiểm tra | Kết quả trên máy ngày 15/12/2026 |
| --- | ---: |
| Giao dịch × đặc trưng | 4.096 × 58 |
| Số giá trị được so sánh, gồm cả `null` | 237.568 |
| Khóa, kiểu dữ liệu, vị trí `null` và số nguyên | Khớp toàn bộ |
| Sai số tuyệt đối lớn nhất với ngưỡng dưới `1e-6` | **0** |

Kết quả chỉ áp dụng cho đoạn đầu Train và các tình huống giả lập đã nêu. **Ngày 15** sẽ kiểm tra 1.000 giao dịch ngẫu nhiên với lịch sử trước đó. Ngày 14 không huấn luyện lại mô hình, không chấm lại Test và giữ nguyên 432 cột đầu vào của mô hình đã chọn.
