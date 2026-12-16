# Ngày 7 · So sánh số tiền với lịch sử và nhóm sản phẩm

[Trang dự án](../../README.md) · [Lịch sử Ngày 6](../day-06/README.md) · [Mã tính đặc trưng](../../src/fraud_detection/behavior.py)

## Phần 1 · Mức chênh lệch theo UID và thiết bị

Gọi `A` là số tiền hiện tại và `t` là thời điểm giao dịch. Cửa sổ `w` chỉ gồm các giao dịch có cùng khóa và thỏa `t − w ≤ TransactionDT < t`. Mỗi giao dịch có cùng trọng số khi tính trung bình, kể cả khi nhiều giao dịch xảy ra trong cùng một giây. Tất cả giao dịch tại giây hiện tại đều bị loại khỏi lịch sử.

Hai tỷ lệ chính là `uid_amt_over_mean_30d` và `uid_amt_over_max_7d`. Tỷ lệ bằng 2 nghĩa là số tiền hiện tại gấp đôi mức tham chiếu tương ứng. Với mẫu số bằng 0, thiếu khóa hoặc chưa có lịch sử, tỷ lệ nhận `null`. Nếu số tiền hiện tại bằng 0 và mẫu số dương thì tỷ lệ bằng 0. Tính bằng `Float64` và không làm tròn theo giao dịch.

## Phần 2 · Bối cảnh theo ProductCD

Mỗi giao dịch được so sánh với các giao dịch **trước đó** cùng mã sản phẩm của mọi UID. Tỷ lệ chính `product_amt_over_mean_all` dùng toàn bộ lịch sử trước giây hiện tại. Ba cửa sổ ngắn hơn phản ánh biến động gần đây. Số giao dịch đi kèm cho biết trung bình được tính từ bao nhiêu quan sát.

Lịch sử nối tiếp qua các ranh giới phân tập. Giả định khi ra quyết định đã biết số tiền và mã sản phẩm của các giao dịch trước đó. Không dùng nhãn gian lận để tính các mốc tham chiếu.

## Phần 3 · Phân biệt khóa mới và khóa thiếu

| Trạng thái tại thời điểm chấm điểm | `is_missing_uid` | `is_new_uid` | Trung bình UID trong 30 ngày |
| --- | ---: | ---: | --- |
| Thiếu UID | 1 | null | null |
| Có UID, chưa từng xuất hiện ở giây trước | 0 | 1 | null |
| Từng gặp nhưng lần gần nhất đã quá 30 ngày | 0 | 0 | null |
| Có lịch sử trong 30 ngày | 0 | 0 | Trung bình của các giao dịch trong cửa sổ |

DeviceInfo dùng cùng quy tắc. Giao dịch thiếu UID vẫn có thể dùng lịch sử thiết bị hoặc sản phẩm. Khóa trống hay chỉ có khoảng trắng được xử lý như khóa thiếu. Không gom các khóa thiếu vào cùng một nhóm.

**Quy tắc dùng lại khi xử lý trực tuyến.** Đọc trạng thái trước giây hiện tại, tính đặc trưng rồi mới cập nhật lịch sử. Các giao dịch cùng giây phải nhận cùng mốc tham chiếu nếu có cùng khóa. Giữ mốc từng gặp độc lập với việc hết hạn lịch sử 30 ngày. Với ProductCD, giữ tổng tiền và số giao dịch tích lũy để tính trung bình toàn bộ quá khứ. Hàm `comparison_expressions()` dùng chung cho một dòng hoặc cả bảng khi đã có các mốc tham chiếu. Phần Redis và đối chiếu thực tế với dịch vụ trực tuyến thuộc Ngày 14–15.

[Kiểm thử tính toán](../../tests/test_behavior.py) đối chiếu các cột với cách lọc trực tiếp, kiểm tra biên thời gian, nhóm đồng giây, khóa trống, mẫu số bằng 0 và UID quay lại. Chạy lại bằng `uv run --locked pytest -q tests/test_behavior.py`.

## Phần 4 · Danh mục 58 đặc trưng

Trong tên cột, `k` là `uid` hoặc `device`. Hậu tố `v` nhận `1h`, `6h`, `24h`, `7d`. Hậu tố `w` nhận `24h`, `7d`, `30d`. Riêng sản phẩm dùng `p` gồm ba cửa sổ `w` và `all` cho toàn bộ quá khứ.

| Nhóm | Tên cột | Số cột | Ý nghĩa |
| --- | --- | ---: | --- |
| Velocity | `{k}_txn_count_{v}` | 8 | Số giao dịch trong cửa sổ của cùng khóa |
| Velocity | `{k}_amt_sum_{v}` | 8 | Tổng số tiền trong cửa sổ của cùng khóa |
| Velocity | `time_since_last_txn`, `device_time_since_last_txn` | 2 | Số giây từ lần giao dịch trước của UID hoặc thiết bị |
| Deviation | `{k}_mean_amt_{w}` | 6 | Số tiền trung bình của các giao dịch cùng khóa |
| Deviation | `{k}_max_amt_{w}` | 6 | Số tiền cao nhất của các giao dịch cùng khóa |
| Deviation | `{k}_amt_over_mean_{w}` | 6 | Số tiền hiện tại chia cho trung bình cùng khóa |
| Deviation | `{k}_amt_over_max_{w}` | 6 | Số tiền hiện tại chia cho cực đại cùng khóa |
| Context | `is_missing_{k}` | 2 | Cờ thiếu khóa |
| Context | `is_new_{k}` | 2 | Cờ khóa hợp lệ chưa xuất hiện ở giây trước |
| Context | `product_txn_count_{p}` | 4 | Số giao dịch cùng ProductCD dùng làm tham chiếu |
| Context | `product_mean_amt_{p}` | 4 | Số tiền trung bình theo ProductCD |
| Context | `product_amt_over_mean_{p}` | 4 | Số tiền hiện tại chia cho trung bình theo ProductCD |

Ba nhóm gồm 18 cột Velocity, 24 cột Deviation và 16 cột Context. Danh sách tên đầy đủ theo đúng thứ tự nằm trong trường `groups` của `features.json`. Dùng hai cột `TransactionDT`, `TransactionID` để ghép một dòng với một dòng. Hai khóa này nằm ngoài danh sách 58 đặc trưng.

## Kết quả trên IEEE-CIS

`make reproduce` đã tạo **590.540 dòng**. Mỗi giao dịch có đúng một dòng đặc trưng. Thống kê bên dưới chỉ dùng Train và Calibration. Chưa đánh giá mô hình trên Test.

| Tập | Tổng dòng | Thiếu UID | UID mới | UID đã gặp | Trong đó quay lại sau hơn 30 ngày |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 413.378 | 47.759 | 151.410 | 214.209 | 17.030 |
| Calibration | 59.054 | 6.801 | 15.710 | 36.543 | 5.673 |

Đơn vị là giao dịch. Nếu một UID xuất hiện lần đầu ở nhiều giao dịch cùng giây, tất cả đều có cờ mới. Trên Calibration, 5.673 giao dịch quay lại sau hơn 30 ngày cho thấy việc chỉ kiểm tra cửa sổ trống sẽ gắn nhầm cờ mới.

| Tỷ lệ tính được | Train | Calibration |
| --- | ---: | ---: |
| So với trung bình UID 30 ngày | 197.179 (47,70%) | 30.870 (52,27%) |
| So với cực đại UID 7 ngày | 139.172 (33,67%) | 19.491 (33,01%) |
| So với trung bình tích lũy ProductCD | 413.373 (99,9988%) | 59.054 (100%) |

Tỷ lệ phần trăm dùng toàn bộ giao dịch trong từng tập làm mẫu số. Trên Calibration, mốc theo ProductCD vẫn có sẵn cho cả 6.801 giao dịch thiếu UID. Đây là độ phủ của dữ liệu. Chưa biết mức đóng góp của từng nhóm vào kết quả mô hình.

### Kiểm tra và tái lập

- [Kiểm thử thời gian](../../tests/test_leakage.py) thay đổi nhãn, dữ liệu tương lai, thứ tự đầu vào và số tiền của giao dịch cùng giây. [Kiểm thử quy trình](../../tests/test_behavior_run.py) chạy trên đầu vào không có nhãn và kiểm tra phát hiện bảng bị sửa.
- Bản đối chiếu trên máy giữ nguyên 18 cột Ngày 6. Phép tính độc lập bằng tìm kiếm nhị phân, tổng cộng dồn và hàng đợi theo thời gian khớp 23.621.600 giá trị mới, kể cả vị trí trống. Thử lại các công thức tỷ lệ và cờ cho từng dòng riêng lẻ cho cùng kết quả trên dữ liệu giả lập.
- SHA-256 của `data/interim/features.parquet` trên máy là `5339ea4bd54f4e5b15e820f9b4537df065dee65be323f47ce52292ce29f98ece`. Giữ bảng và dữ liệu gốc riêng tư.

Từ thư mục dự án, dùng hai CSV huấn luyện IEEE-CIS trong `data/raw/` hoặc `data/interim/merged.parquet` đã xác minh. Bảng Ngày 6 nếu đã có sẽ được đối chiếu trước khi ghi kết quả.

| Việc | Lệnh hoặc hướng dẫn |
| --- | --- |
| Tạo lại trên Linux | `uv run --locked make reproduce-day07` |
| Tạo lại trên Windows có MinGW | `uv run --locked mingw32-make reproduce-day07` |
| Dùng Python trực tiếp | `uv run --locked python -X utf8 src/features_offline.py --behavior` |
| Đối chiếu lại mà không ghi đè | `uv run --locked python -X utf8 src/features_offline.py --behavior --verify-only` |
| Chạy trên Kaggle | [Notebook Ngày 7](../../notebooks/06_deviation_context.ipynb) · [Hướng dẫn chạy](../../notebooks/README.md) |

[Chương trình](../../src/features_offline.py) ghi Parquet và tệp `.sha256` vào `data/interim/`. Trong `artifacts/day-07/`, `README.md` ghi kết quả lần chạy, còn `features.json` chứa kiểu dữ liệu, nhóm cột, độ phủ và mã băm. Kaggle còn lưu biểu đồ `behavior_coverage.png`.
