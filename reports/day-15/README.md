# Ngày 15 · Đối chiếu đặc trưng Redis với Polars

[Trang dự án](../../README.md) · [Chia tập Ngày 2](../day-02/README.md) · [Đặc trưng Ngày 7](../day-07/README.md) · [Redis Ngày 14](../day-14/README.md)

**Đạt ngày 16/12/2026.** Redis và Polars khớp cả 58 đặc trưng trên mẫu ngẫu nhiên và trên toàn bộ Train. Sai số tuyệt đối lớn nhất bằng **0**. [Kết quả tổng hợp](parity.json)

## Phần 1 · Chọn mẫu và giữ lịch sử

[Chương trình đối chiếu](../../app/day15.py) kiểm tra SHA-256 của `merged.parquet`, dựng lại cách chia theo thời gian từ hai cột khóa và đối chiếu với chỉ mục Ngày 2. Chỉ các trường thô cần tính đặc trưng của **Train** được đưa vào phép thử. Chương trình dừng nếu khóa giao dịch không khớp. Không dùng nhãn, không huấn luyện mô hình và không đánh giá lại Test.

Lấy ngẫu nhiên 1.000 vị trí khác nhau trên toàn bộ Train bằng `Random(seed).sample` với seed từ [config.yaml](../../config.yaml). Chọn vị trí trước khi tính đặc trưng. Sắp xếp theo `TransactionDT` rồi `TransactionID`. Mỗi giao dịch được tính trong lịch sử đầy đủ, kể cả những dòng ngoài mẫu. Nếu chỉ nạp 1.000 dòng được chọn, một UID từng giao dịch ở dòng khác có thể bị coi là mới.

- **Polars** dùng lại `behavior_features(with_uid(events))` của Ngày 7. Máy từ chối đọc `features.parquet`, nên chương trình tính lại bảng đối chiếu từ dữ liệu thô.
- **Redis** bắt đầu với vùng khóa riêng rỗng và nhận lần lượt toàn bộ lịch sử. Nó tự tạo UID từ `card1`, `addr1` và `D1`. Các khóa tạm được dọn theo từng lô kể cả khi phép so sánh thất bại.
- **Tiêu chí đạt** gồm đúng khóa, thứ tự, tên cột, kiểu dữ liệu, vị trí `null` và giá trị nguyên. Số thực phải hữu hạn và có sai số tuyệt đối nhỏ hơn `1e-6`, không cộng dung sai tương đối. Áp dụng cùng tiêu chí cho mẫu ngẫu nhiên và toàn bộ Train.

## Phần 2 · Kết quả trên IEEE-CIS

Chạy `make reproduce-day15` với Redis 7.4.12 và seed 42. Mẫu ngẫu nhiên nằm trong tập Train, nên số giá trị của hai dòng trong bảng có phần trùng nhau.

| Phạm vi | Giao dịch | Giá trị đối chiếu, gồm cả `null` | Sai số tuyệt đối lớn nhất |
| --- | ---: | ---: | ---: |
| Mẫu ngẫu nhiên | 1.000 | 58.000 | 0 |
| Toàn bộ Train | 413.378 | 23.975.924 | 0 |

Trong mẫu có 122 giao dịch thiếu UID, 356 giao dịch của UID mới và 522 giao dịch của UID đã xuất hiện. Có 67 giao dịch trùng giây với ít nhất một giao dịch khác trong Train. Cả 26.133 vị trí `null` của mẫu đều khớp, kể cả những tỷ lệ chưa có giá trị tham chiếu.

Không phát hiện sai lệch cần sửa trong Lua hay công thức cửa sổ. Phép kiểm tra xác nhận hai cách tính cho cùng kết quả trên dữ liệu đã chạy. Hai phía dùng chung công thức tạo UID và các tỷ lệ, nên lỗi chung trong các công thức đó có thể không bộc lộ khi chỉ so sánh hai bảng.

## Phần 3 · Kiểm thử biên và phát hiện sai lệch

[Kiểm thử Ngày 15](../../tests/test_parity.py) dùng Redis thật với dữ liệu giả lập để GitHub Actions có thể chạy mà không cần tệp IEEE-CIS. Bộ kiểm thử gọi cùng hàm đối chiếu trên 1.000 giao dịch ngẫu nhiên trong lịch sử 2.500 dòng. Các ca sát biên cửa sổ còn được gửi từng giao dịch qua `FeatureStore.process()` và đối chiếu với kết quả tính tay.

| Tình huống | Điều kiện kiểm tra |
| --- | --- |
| Biên 1 giờ, 6 giờ, 24 giờ, 7 ngày và 30 ngày | Hai giao dịch 20 và 40 ở biên trái đều được tính. Hai giao dịch 100 và 200 cùng giây hiện tại đều bị loại. Sang giây sau, hai giao dịch cũ rời cửa sổ và hai giao dịch vừa ghi cùng được tính. |
| Sai số tuyệt đối | Chấp nhận `5e-7`, từ chối đúng `1e-6`. Từ chối sai số lớn hơn ngưỡng cả khi giá trị gốc rất lớn. Từ chối `NaN` và vô cực ngay cả khi hai phía giống nhau. |
| Sai dữ liệu | Phát hiện đảo thứ tự, đổi kiểu cột, đếm sai, thay `null` bằng 0 và sửa chỉ mục chia tập. |
| Ngắt giữa lần chạy | Chỉ xóa các khóa tạm của lần bị ngắt. Lịch sử có sẵn ở vùng khóa khác vẫn dùng được. |

Đã chạy đủ **229 kiểm thử** trên máy, gồm **12 kiểm thử Ngày 15**. Ruff đạt cả kiểm tra mã và định dạng. Đã chạy lại phép đối chiếu Ngày 14 trên 4.096 giao dịch đầu Train, sai số lớn nhất vẫn bằng 0.

## Phần 4 · Tái lập trên máy

Từ thư mục gốc của dự án, chạy trong PowerShell với Docker Desktop đã khởi động.

```powershell
uv sync --locked
docker compose up -d --wait redis
$env:FRAUD_REDIS_REQUIRED = "1"
uv run --locked pytest -q -W error tests/test_parity.py tests/test_feature_store.py
uv run --locked pytest -q -W error
```

Để đối chiếu trên Train thật, cần `data/interim/merged.parquet` khớp cấu hình. Chương trình kiểm tra `split_index.parquet` nếu có và tạo lại bằng quy tắc Ngày 2 nếu thiếu.

```powershell
uv run --locked mingw32-make reproduce-day15
```

Trên Linux dùng `uv run --locked make reproduce-day15`. Kết quả cục bộ nằm trong `artifacts/day-15/README.md` và `artifacts/day-15/parity.json`. Chỉ công bố số liệu tổng hợp. Mô hình và kết quả đã chốt ở Ngày 13 được giữ nguyên.
