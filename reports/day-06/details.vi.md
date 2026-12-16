# Ngày 6 · Lịch sử giao dịch theo UID và DeviceInfo

[Trang dự án](../../README.md) · [Cách tạo UID](../day-03/README.md) · [Mốc so sánh B2](../day-05/README.md)

## Phần 1 · Số giao dịch và tổng tiền

[Hàm tính đặc trưng](../../src/fraud_detection/features_offline.py) dùng hai khóa độc lập. `uid` là khóa gần đúng đã tạo ở Ngày 3. `DeviceInfo` được so khớp theo đúng chuỗi gốc và phân biệt chữ hoa, chữ thường. Nhiều người có thể dùng cùng chuỗi mô tả thiết bị, do đó số lần xuất hiện của chuỗi chưa đủ để xác định một thiết bị vật lý.

| Nhóm cột | Ý nghĩa tại thời điểm giao dịch |
| --- | --- |
| `uid_txn_count_{w}` | Số giao dịch trước đó của cùng UID trong cửa sổ |
| `uid_amt_sum_{w}` | Tổng tiền của những giao dịch đó |
| `device_txn_count_{w}` | Số giao dịch trước đó có cùng chuỗi DeviceInfo trong cửa sổ |
| `device_amt_sum_{w}` | Tổng tiền của những giao dịch đó |

Mỗi nhóm có bốn hậu tố `1h`, `6h`, `24h`, `7d`. Số lượng có kiểu `UInt32`. Tổng tiền dùng `Float64`, không làm tròn theo giao dịch. Nếu có khóa nhưng cửa sổ trống, cả hai bằng 0. Khi khóa thiếu hoặc chỉ có khoảng trắng, toàn bộ đặc trưng của khóa đó là `null`. Khóa còn lại vẫn được tính độc lập.

## Phần 2 · Biên thời gian và giao dịch cùng giây

Tại giây `t`, cửa sổ rộng `w` giây lấy các giao dịch thỏa **`t − w ≤ TransactionDT < t`**. Giao dịch đúng mốc đầu được tính. Giao dịch hiện tại và tất cả giao dịch cùng giây đều bị loại. `TransactionID` chỉ dùng để xác định dòng và sắp thứ tự đầu ra.

Quy trình gộp số giao dịch và tổng tiền theo từng khóa, từng giây trước khi dùng Polars `rolling(closed="left")`. Kết quả mỗi cửa sổ được ghép lại bằng khóa và giây. Nhờ vậy, các giao dịch cùng giây nhận cùng lịch sử và vẫn được đếm riêng cho các giây tiếp theo. Lịch sử được giữ liên tục qua ranh giới phân tập.

## Phần 3 · Thời gian từ lần giao dịch trước

- `time_since_last_txn` là số giây từ lần gần nhất có cùng UID.
- `device_time_since_last_txn` dùng cùng quy tắc cho DeviceInfo.

Hai cột này có kiểu `Int64`. Chỉ xét giây nhỏ hơn `t`, kể cả khi lần gần nhất đã cách hơn 7 ngày. Nếu không có lịch sử hoặc thiếu khóa, giá trị là `null`.

[Kiểm thử cửa sổ](../../tests/test_velocity.py) đối chiếu mọi cột với cách lọc trực tiếp, gồm các mốc biên, khóa trống và giao dịch đồng thời. [Kiểm thử rò rỉ](../../tests/test_leakage.py) thay đổi thứ tự đầu vào, nhãn, số tiền hiện tại và dữ liệu tương lai rồi kiểm tra các dòng trước đó. Chạy lại bằng `uv run --locked pytest -q tests/test_velocity.py tests/test_leakage.py`.

## Phần 4 · Kết quả trên IEEE-CIS

Lệnh `make reproduce` đã tạo **590.540 dòng, 18 đặc trưng và 2 cột khóa**. Mỗi giao dịch xuất hiện đúng một lần. Bảng bao phủ cả ba phân tập theo yêu cầu tạo đặc trưng ngoại tuyến. Bước tính lịch sử chỉ đọc các trường định danh, thời điểm, số tiền và mô tả thiết bị. Chưa huấn luyện mô hình với các cột mới hoặc đánh giá trên Test.

### Bao nhiêu giao dịch có lịch sử?

Mỗi ô cửa sổ đếm số giao dịch có ít nhất một giao dịch trước đó với cùng khóa trong khoảng tương ứng. Cột cuối bỏ giới hạn độ dài cửa sổ. Một giao dịch có thể xuất hiện ở nhiều cột.

| Tập | Khóa | Tổng dòng | Có khóa | 1 giờ | 6 giờ | 24 giờ | 7 ngày | Từng gặp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | UID | 413.378 | 365.619 | 47.441 | 72.048 | 94.442 | 139.172 | 214.209 |
| Train | DeviceInfo | 413.378 | 91.362 | 74.343 | 78.708 | 82.110 | 87.330 | 89.816 |
| Calibration | UID | 59.054 | 52.253 | 6.048 | 8.821 | 11.664 | 19.491 | 36.543 |
| Calibration | DeviceInfo | 59.054 | 8.174 | 5.457 | 6.159 | 6.714 | 7.607 | 8.081 |

Trong cửa sổ 7 ngày, tỷ lệ có lịch sử UID trên toàn bộ giao dịch là 33,67% ở Train và 33,01% ở Calibration. Với DeviceInfo, tỷ lệ này giảm từ 21,13% xuống 12,88%. Độ phủ thay đổi giữa các giai đoạn, nên cần đánh giá riêng mức đóng góp của nhóm đặc trưng thiết bị khi so sánh mô hình.

Trên Calibration, 17.052 giao dịch có UID đã xuất hiện trong quá khứ nhưng không xuất hiện trong 7 ngày gần nhất. Khi xây dựng phần xử lý trực tuyến, cần giữ thời điểm gần nhất của khóa lâu hơn 7 ngày để tính đúng `time_since_last_txn`.

### Đối chiếu và sử dụng

- Bản đối chiếu trên máy đã khớp từng dòng với bảng phân tập và bảng UID. Kiểm tra độc lập bằng tìm kiếm nhị phân theo thời gian và tổng tiền cộng dồn cho cùng 10.629.720 giá trị, kể cả vị trí trống. Tính lại bằng một luồng và bốn luồng đều khớp.
- SHA-256 của `data/interim/velocity.parquet` trên máy là `6af44887c353cbc5a6dbcbc60f21e294aedc15701c39e039834355c648536392`. Giữ dữ liệu này riêng tư.
- Ghép bằng cả `TransactionDT` và `TransactionID`, kiểm tra quan hệ một dòng với một dòng. Hai cột khóa không nằm trong 18 đặc trưng mới.
- [Kiểm thử quy trình](../../tests/test_velocity_run.py) chạy từ hai CSV giả lập, kiểm tra bảng đầu ra, phát hiện tệp bị sửa và từ chối bảng UID sai.

## Tái lập

Từ thư mục gốc, cần hai CSV huấn luyện của cuộc thi trong `data/raw/` hoặc `data/interim/merged.parquet` khớp SHA-256 Ngày 1.

| Việc | Lệnh hoặc hướng dẫn |
| --- | --- |
| Tạo bảng trên Linux | `uv run --locked make reproduce-day06` |
| Tạo bảng trên Windows có MinGW | `uv run --locked mingw32-make reproduce-day06` |
| Tạo trực tiếp bằng Python | `uv run --locked python -X utf8 src/features_offline.py` |
| Tính lại và kiểm tra, giữ nguyên kết quả đã lưu | `uv run --locked python -X utf8 src/features_offline.py --verify-only` |
| Chạy trên Kaggle | [Notebook Ngày 6](../../notebooks/05_velocity.ipynb) và [hướng dẫn](../../notebooks/README.md) |

[Chương trình chạy](../../src/features_offline.py) kiểm tra dữ liệu nguồn, phân tập và UID, sau đó lưu Parquet kèm tệp `.sha256`. Trong `artifacts/day-06/`, `README.md` ghi kết quả lần chạy và `velocity.json` chứa tên cột, kiểu dữ liệu, độ rộng cửa sổ, số liệu và mã băm. Notebook Kaggle còn tạo biểu đồ `velocity_coverage.png`.
