# Ngày 5 · Chọn ngưỡng B2 và ước lượng khoảng tin cậy

[Trang dự án](../../README.md) · [B0 và B1](../day-04/README.md) · [Cấu hình](../../config.yaml)

## Phần 1 · Một ngưỡng cố định cho LightGBM

B2 dùng nguyên xác suất LightGBM của B1. Mỗi giao dịch bị chặn khi xác suất **lớn hơn hoặc bằng ngưỡng**. Mục tiêu là giảm tổng thiệt hại mô phỏng trên Calibration. Nếu số tiền giao dịch là `A`, chi phí bỏ sót là `A`, chi phí chặn nhầm là `5 + 0,15 × A`, quyết định đúng có chi phí bằng 0. Giới hạn FPR 1% của Ngày 4 chỉ dùng để báo cáo khả năng xếp hạng.

[Hàm tìm ngưỡng](../../src/fraud_detection/threshold.py) sắp xếp điểm giảm dần rồi cộng dồn [chi phí của từng hành động](../../src/fraud_detection/evaluate.py). Thuật toán xét mọi cách chặn khả thi với ngưỡng trong [0, 1] và giữ nguyên nhóm đồng điểm. Mỗi cách chỉ cần tính một lần. Nếu bằng chi phí thì ưu tiên chặn ít giao dịch hơn.

Khi hai mức điểm kề nhau cho phép nhiều ngưỡng cùng tạo ra quyết định tốt nhất, chọn trung điểm để hạn chế ảnh hưởng của sai số số thực. Trường hợp chặn toàn bộ dùng 0, cho qua toàn bộ dùng 1 nếu điểm cao nhất nhỏ hơn 1. Khi chạy lại, dùng ngưỡng đầy đủ trong `policy.json`.

[Kiểm thử](../../tests/test_threshold.py) đối chiếu với cách thử trực tiếp từng phương án trên dữ liệu giả lập, bao gồm điểm bằng nhau, điểm sát nhau, biên 0 và 1, chi phí bằng nhau và cả bốn loại quyết định. Chạy bằng `uv run --locked pytest -q tests/test_threshold.py`.

## Phần 2 · Block bootstrap theo thời gian

[Hàm bootstrap](../../src/fraud_detection/bootstrap.py) nhận thời điểm và chi phí của hai chính sách trên cùng giao dịch. Cấu hình dùng seed 42, 5.000 lần lấy mẫu và khoảng tin cậy 95%.

1. Chia theo `TransactionDT` thành khối 24 giờ liên tiếp, bắt đầu tại giao dịch đầu tiên. Giữ toàn bộ các giao dịch cùng giây và cả khối cuối chưa đủ 24 giờ.
2. Nếu có K khối có giao dịch, mỗi lần lấy K khối có hoàn lại. B1 và B2 dùng đúng cùng các khối. Giữ nguyên hai ngưỡng trong mọi lần lấy mẫu.
3. Tính chi phí trung bình trên mỗi giao dịch của mẫu rồi nhân với số giao dịch Calibration ban đầu. Cách này giữ cùng quy mô so sánh khi các khối có lưu lượng khác nhau.
4. Lấy phân vị 2,5% và 97,5% của chi phí mỗi phương án và của **chênh lệch B1 trừ B2 trong từng lần lấy mẫu**. Giá trị dương nghĩa là B2 có chi phí thấp hơn.

[11 kiểm thử](../../tests/test_bootstrap.py) kiểm tra kết quả với cách ghép từng dòng theo khối đã rút, số giao dịch không đều, mốc biên, khối cuối, tính tái lập và dữ liệu lỗi. Chạy bằng `uv run --locked pytest -q tests/test_bootstrap.py`.

## Phần 3 · Kết quả trên Calibration

**B2 là mốc so sánh chính từ Ngày 5.** Trên 59.054 giao dịch, B2 giảm thiệt hại mô phỏng **52.130,03 USD (21,84%)** so với B1. Đổi lại, tỷ lệ chặn nhầm tăng từ 0,290% lên 2,502%.

Bảng dưới lấy từ `make reproduce` với đầu vào là dự đoán Kaggle Ngày 4. Lần chạy lại từ đầu trên máy cho cùng ngưỡng và quyết định. Có 2.061 giao dịch gian lận và 56.993 giao dịch hợp lệ. Đã xét 58.286 phương án. Ngưỡng được chọn là `0.12127127048161912`. Không dùng Test để chọn ngưỡng, tính chi phí hoặc bootstrap.

| Phương án | Ngưỡng | Chặn đúng | Chặn nhầm | Bỏ sót | Cho qua đúng | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 0,5 | 798 | 165 | 1.263 | 56.828 | 38,72% | 0,290% |
| B2 | 0,12127 | 1.268 | 1.426 | 793 | 55.567 | 61,52% | 2,502% |

| Chi phí mô phỏng (USD) | B1 | B2 | Mức giảm của B2 |
| --- | ---: | ---: | ---: |
| Bỏ sót | 232.909,48 | 137.627,25 | 95.282,23 |
| Chặn nhầm | 5.794,94 | 48.947,14 | −43.152,20 |
| **Tổng cộng** | **238.704,42** | **186.574,40** | **52.130,03** |

B2 chặn thêm 470 giao dịch gian lận và 1.261 giao dịch hợp lệ. Giá trị gian lận tránh bỏ sót cao hơn phần chi phí chặn nhầm tăng thêm theo ma trận giả định. Các tổng và chênh lệch được tính trước khi làm tròn. Vì chỉ đổi ngưỡng, cả hai phương án có cùng PR-AUC (0,597552) và Brier (0,020389).

### Khoảng tin cậy 95% có điều kiện theo ngưỡng

Từ giây 10.438.003 đến giây 12.192.842 có 20 khối trọn 24 giờ và một khối cuối gồm 1.236 giao dịch. Bảng sử dụng 5.000 mẫu cặp từ 21 khối đó.

| Đại lượng (USD mô phỏng) | Ước lượng | Cận dưới | Cận trên |
| --- | ---: | ---: | ---: |
| Chi phí B1 | 238.704,42 | 200.819,73 | 284.845,62 |
| Chi phí B2 | 186.574,40 | 159.508,59 | 215.383,64 |
| B1 trừ B2 | 52.130,03 | 30.466,75 | 80.604,81 |

**Giới hạn diễn giải.** Khoảng chênh lệch nằm trên 0 khi giữ cố định hai ngưỡng. B2 được chọn và đánh giá trên cùng Calibration nên mức giảm có thể lạc quan. Chỉ có 21 khối và khoảng này chưa phản ánh bất định do chọn ngưỡng, huấn luyện lại mô hình hay thay đổi phân bố ở giai đoạn sau. Đây là lần chạy thử phương pháp trước đánh giá cuối.

## Tái lập và kiểm tra

[Quy trình Ngày 5](../../src/fraud_detection/day05.py) kiểm tra phân tập, nhãn, số tiền, cấu hình và dự đoán Ngày 4 trước khi chọn B2. [Kiểm thử toàn quy trình](../../tests/test_day05.py) so sánh lần chạy mới với lần dùng lại dự đoán, kiểm tra phát hiện chính sách bị sửa và từ chối đầu vào mang nhãn Test.

- **Chạy từ đầu trên máy** với `uv run --locked make reproduce-day05` hoặc `uv run --locked mingw32-make reproduce-day05` trên Windows có MinGW. Cần hai CSV huấn luyện trong `data/raw/` hoặc Parquet đã xác minh trong `data/interim/`.
- **Dùng lại dự đoán** khi đã có Parquet gốc và bảng phân tập. Ví dụ trên Windows, chạy `uv run --locked mingw32-make reproduce-day05 BASELINE_DIR=artifacts/day-04 REPORT_DIR=artifacts/day-05-replay`. Có thể thay `BASELINE_DIR` bằng thư mục Output Ngày 4 từ Kaggle.
- **Kiểm tra bản đã lưu** bằng `uv run --locked python -m fraud_detection.day05 --verify-only`. Nếu đã dùng thư mục riêng, truyền thêm `--baseline-dir` và `--report-dir` tương ứng. Lệnh tính lại ngưỡng, đường chi phí và từng lần bootstrap mà không ghi đè kết quả.
- **Chạy trên Kaggle** theo [hướng dẫn](../../notebooks/README.md) với [notebook Ngày 5](../../notebooks/04_threshold_bootstrap.ipynb).

| Đầu ra trong `artifacts/day-05/` hoặc Kaggle Output | Nội dung |
| --- | --- |
| `day-04/` | Mô hình, bảng mã và dự đoán Calibration khi chạy từ đầu |
| `policy.json` | Ngưỡng B2 đầy đủ, quy tắc chặn, ma trận chi phí và mã băm của đầu vào |
| `metrics.json`, `README.md` | Số liệu chi tiết và báo cáo từng lần chạy |
| `threshold_curve.parquet` | Ngưỡng đại diện, số lần chặn và chi phí của từng phương án |
| `bootstrap.parquet` | Chi phí B1, chi phí B2 và chênh lệch trong từng lần lấy mẫu |
| `threshold_bootstrap.png` | Biểu đồ do notebook Kaggle tạo |
