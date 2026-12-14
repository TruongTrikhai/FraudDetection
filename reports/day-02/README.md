# Ngày 2 · Chia theo thời gian và khảo sát dữ liệu

[Trang dự án](../../README.md) · [Dữ liệu đầu vào Ngày 1](../day-01/README.md)

## Chia Train, Calibration và Test

**Đã kiểm thử trên dữ liệu giả lập và chạy trên IEEE-CIS.** [Hàm chia](../../src/fraud_detection/split.py) chỉ đọc `TransactionDT` và `TransactionID` để chọn ranh giới. Đổi nhãn gian lận hoặc đảo thứ tự dòng đầu vào không làm thay đổi kết quả.

Mốc cắt thứ nhất gần tỷ lệ Train trong [cấu hình](../../config.yaml) nhất, đồng thời chừa chỗ cho cả hai tập sau. Mốc thứ hai gần tỷ lệ cộng dồn Train và Calibration nhất trong các mốc còn lại. Khi hai lựa chọn cách đều, lấy mốc sớm hơn. Chỉ đặt mốc giữa hai giây khác nhau. Trong cùng một giây, thứ tự ID giúp kết quả ổn định.

Mỗi giao dịch được gán đúng một lần. Chương trình dừng nếu ID rỗng, trùng, nếu thiếu tập hoặc thời điểm cuối của một tập không nhỏ hơn thời điểm đầu của tập kế tiếp. [Kiểm thử ranh giới](../../tests/test_split.py) bao gồm cả trường hợp có nhiều giao dịch trùng thời điểm ở cả hai mốc cắt.

## Thời gian giả lập

`simulated_at` bằng mốc quy ước `simulated_origin` cộng với số giây `TransactionDT`. Cột này chỉ dùng để đọc biểu đồ và báo cáo. Ngày và múi giờ thực tế của giao dịch chưa được xác định. Phép chia và các cửa sổ thời gian tiếp tục dùng `TransactionDT` gốc.

Kiểm tra từ thư mục gốc bằng `uv run --locked pytest -q tests/test_split.py tests/test_config.py`.

## Kết quả EDA từ `make reproduce`

Đã phân bổ đủ **590.540 giao dịch** trong hai bảng huấn luyện IEEE-CIS đã ghép. Không trùng ID hoặc thời điểm giữa các tập. Cả hai ranh giới đều cho đúng tỷ lệ dự kiến mà không cần tách các giao dịch cùng giây.

| Tập | Giao dịch | Tỷ trọng | Gian lận | Tỷ lệ gian lận | Khoảng TransactionDT, tính bằng giây |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 413.378 | 70% | 14.538 | 3,5169% | 86.400 – 10.437.996 |
| Calibration | 59.054 | 10% | 2.061 | 3,4900% | 10.438.003 – 12.192.842 |
| Test | 118.108 | 20% | 4.064 | 3,4409% | 12.192.900 – 15.811.131 |

Mỗi tập có cả hai lớp và vượt ngưỡng kiểm tra sơ bộ do dự án đặt là 100 ca gian lận. Ngưỡng này chỉ phát hiện tập quá ít ca dương tính. Khả năng hiệu chỉnh xác suất vẫn cần được kiểm tra trên Calibration ở Ngày 10. Chưa dùng Test để lựa chọn tham số, huấn luyện hoặc đánh giá mô hình.

## Thay đổi phân bố theo thời gian

| Tập | Tiền trung bình | Trung vị | P95 | Thiếu DeviceInfo | TV ProductCD | TV card4 | TV DeviceType |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 134,60 | 68,95 | 444,95 | 77,90% | 0 | 0 | 0 |
| Calibration | 132,98 | 67,95 | 424,95 | 86,16% | 0,0937 | 0,0201 | 0,0864 |
| Test | 137,53 | 68,50 | 445,00 | 83,80% | 0,0846 | 0,0122 | 0,0636 |

Tỷ lệ gian lận ở Calibration thấp hơn Train khoảng **0,027 điểm phần trăm**. Trong khi đó, tỷ lệ thiếu `DeviceInfo` tăng **8,26 điểm phần trăm**. Khi tính tần suất giao dịch theo thiết bị, cần xử lý riêng những dòng thiếu định danh để tránh gộp nhiều người thành cùng một thiết bị.

[Mã EDA](../../src/fraud_detection/eda.py) đo khoảng cách biến thiên toàn phần (TV) so với Train bằng một nửa tổng chênh lệch tuyệt đối giữa tỷ trọng các nhóm. Tính cả giá trị thiếu như một nhóm riêng. Trong các cột đã kiểm tra, phân bố `ProductCD` thay đổi nhiều nhất từ Train sang Calibration. Đây là thống kê mô tả, chưa thể suy ra nguyên nhân hoặc mức ảnh hưởng tới mô hình.

## Tái lập và sử dụng kết quả

Ở commit Ngày 2, dùng `uv run --locked make reproduce`. Trên nhánh hiện tại, chạy `uv run --locked make reproduce-day02` hoặc `uv run --locked mingw32-make reproduce-day02` trên Windows dùng MinGW. Có thể chạy [kiểm thử EDA](../../tests/test_eda.py) riêng bằng `uv run --locked pytest -q tests/test_eda.py`.

Chương trình kiểm tra SHA-256 của `data/interim/merged.parquet`. Nếu chưa có Parquet, chương trình đọc hai CSV huấn luyện trong `data/raw/` và so khớp với mã băm Ngày 1 trước khi tiếp tục.

- `data/interim/split_index.parquet` lưu `TransactionID`, `TransactionDT`, `simulated_at` và `split` theo thứ tự thời gian. Ghép lại bằng cả ID và thời điểm để lấy đặc trưng từ bảng gốc. Tránh đưa `split` hoặc `simulated_at` vào mô hình.
- `artifacts/day-02/eda.json` chứa thống kê đầy đủ và mã băm. `artifacts/day-02/README.md` là báo cáo tự sinh.
- SHA-256 của tệp phân tập là `f7fea846e377be50f6aca819af858f03c1e2e5f5532fa5871b88e230525c16f8`.

## Notebook Kaggle

[01_eda_oot_split.ipynb](../../notebooks/01_eda_oot_split.ipynb) chạy cùng lệnh `make reproduce` và hiển thị báo cáo từ các tệp đầu ra. Biểu đồ `drift.png` lấy số liệu tổng hợp trong `eda.json`. [Hướng dẫn Kaggle](../../notebooks/README.md) mô tả cách chạy trong phiên mới, cố định mã nguồn và đối chiếu SHA-256 với máy cá nhân.
