# Ngày 8 · Kiểm tra rò rỉ thời gian và so sánh từng nhóm đặc trưng

[Trang dự án](../../README.md) · [Quy tắc B2](../day-05/README.md) · [Danh mục đặc trưng](../day-07/README.md)

## Phần 1 · Giao dịch tương lai có làm thay đổi quá khứ?

[Kiểm thử tự động](../../tests/test_leakage.py) bắt đầu từ các trường gốc để kiểm tra cả bước tạo UID. Tại mỗi mốc, [hàm kiểm tra](../../src/fraud_detection/leakage.py) so sánh từng ô, bao gồm các vị trí trống, của những giao dịch từ mốc đó trở về trước trong ba tình huống.

- Chỉ đưa các giao dịch đến hết giây đang xét vào hàm tính đặc trưng.
- Bổ sung toàn bộ giao dịch sau mốc.
- Đảo thông tin thẻ, địa chỉ, thiết bị, sản phẩm, thay đổi số tiền của các giao dịch sau mốc rồi xáo trộn thứ tự dòng.

Bộ kiểm thử còn thay thế khóa tương lai bằng khóa chưa từng gặp, đảo hoặc xóa nhãn, đổi số tiền của giao dịch khác cùng giây và kiểm tra các biên từ 1 giờ đến 30 ngày. Số tiền hiện tại được dùng làm tử số cho chính giao dịch đó. Những giao dịch khác cùng giây phải giữ nguyên kết quả.

Một kiểm thử cố tình thêm cực đại của toàn bộ bảng vào đặc trưng quá khứ. Phép đối chiếu phát hiện sai lệch này. Tất cả 14 kiểm thử trong tệp đã đạt. Chạy lại bằng `uv run --locked pytest -q tests/test_leakage.py`.

**Kết quả trên IEEE-CIS.** Khi chạy `make reproduce`, cả 58 đặc trưng trên 413.378 dòng Train giữ nguyên qua ba tình huống. Mốc cuối Train là giây 10.437.996. Phần dữ liệu được thay đổi là 59.054 dòng Calibration. Bảng tính lại từ riêng Train và Calibration khớp với những dòng tương ứng của Ngày 7 trên máy. Không đưa nhãn vào bước tạo lịch sử.

## Phần 2 · So sánh từng nhóm với B2

**B2 có tổng chi phí mô phỏng thấp nhất trên Calibration.** Chưa có nhóm nào giúp giảm chi phí khi thêm riêng vào B2. Deviation cho kết quả gần B2 nhất, với chi phí cao hơn 1.289,11 USD (0,69%).

[Quy trình so sánh](../../src/fraud_detection/ablation.py) huấn luyện riêng bốn mô hình LightGBM 4.7.0 với cùng tham số mặc định, seed 42 và 4 luồng CPU. Bảng mã chỉ học từ Train. Cả bốn dùng 432 cột gốc. Mỗi phiên bản mở rộng chỉ nhận thêm đúng một nhóm trong danh mục Ngày 7.

Mỗi mô hình chọn một ngưỡng cố định trên cùng 59.054 giao dịch Calibration, gồm 2.061 ca gian lận. Tất cả dùng cùng [quy tắc chọn ngưỡng](../../src/fraud_detection/threshold.py) và [ma trận chi phí](../../config.yaml). Không giới hạn FPR khi tối ưu chi phí. Bảng dưới từ `make reproduce` trên máy. Ngưỡng được làm tròn để hiển thị.

| Cấu hình | Số cột | Ngưỡng | PR-AUC | Recall | FPR | Chi phí (USD) | Tăng so với B2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | 432 | 0,12127127 | 0,597552 | 61,52% | 2,50% | 186.574,40 | — |
| B2 + Velocity | 450 | 0,12705457 | 0,594284 | 60,36% | 2,35% | 192.875,84 | 3,38% |
| B2 + Deviation | 456 | 0,13390172 | 0,593410 | 59,87% | 2,26% | 187.863,50 | 0,69% |
| B2 + Context | 448 | 0,13726991 | 0,589387 | 60,07% | 2,12% | 189.901,98 | 1,78% |

### Vì sao chặn nhầm ít hơn mà tổng chi phí vẫn tăng?

| Cấu hình | Chặn đúng | Chặn nhầm | Bỏ sót | Chi phí chặn nhầm (USD) | Chi phí bỏ sót (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| B2 | 1.268 | 1.426 | 793 | 48.947,14 | 137.627,25 |
| B2 + Velocity | 1.244 | 1.342 | 817 | 45.760,48 | 147.115,37 |
| B2 + Deviation | 1.234 | 1.289 | 827 | 45.851,13 | 142.012,37 |
| B2 + Context | 1.238 | 1.211 | 823 | 41.730,21 | 148.171,76 |

Context chặn nhầm ít hơn 215 giao dịch, giảm 7.216,93 USD chi phí chặn nhầm. Tuy nhiên, mô hình bỏ sót thêm 30 ca, làm chi phí bỏ sót tăng 10.544,51 USD. Chênh lệch ròng là 3.327,58 USD. Velocity và Deviation cũng có chi phí bỏ sót tăng nhiều hơn khoản tiết kiệm từ chặn nhầm. Các phép cộng trừ dùng số gốc trước khi làm tròn.

## Phần 3 · Kiểm tra ảnh hưởng của ngưỡng và biến động theo thời gian

Cột đầu tiên dùng ngưỡng B2 `0.12127127048161912` cho cả ba mô hình mở rộng. Các cột còn lại dùng ngưỡng riêng của từng mô hình ở Phần 2. **Mức giảm = chi phí B2 trừ chi phí sau khi thêm nhóm**, vì vậy số âm là chi phí tăng.

| Nhóm thêm vào | Chi phí tại ngưỡng B2 (USD) | Mức giảm với ngưỡng riêng (USD) | Khoảng 95% của mức giảm (USD) |
| --- | ---: | ---: | ---: |
| Velocity | 195.616,90 | −6.301,45 | [−13.512,56 đến −207,72] |
| Deviation | 190.095,00 | −1.289,11 | [−10.657,03 đến 7.240,12] |
| Context | 191.696,09 | −3.327,58 | [−14.162,89 đến 6.156,66] |

Khi dùng chung ngưỡng, cả ba phương án vẫn tốn hơn B2. [Block bootstrap](../../src/fraud_detection/bootstrap.py) lấy 5.000 mẫu cặp từ 21 khối thời gian 24 giờ, giữ cả khối cuối và quy về cùng số giao dịch. Khoảng của Velocity nằm dưới 0. Khoảng của Deviation và Context chứa 0 nên hướng chênh lệch của hai nhóm này còn chưa rõ.

**Giới hạn.** Các khoảng trên giữ cố định mô hình và ngưỡng. Chúng chưa phản ánh việc chọn ngưỡng trên chính Calibration, huấn luyện lại hoặc so sánh đồng thời nhiều nhóm. Chưa kiểm tra tác động của việc ghép nhiều nhóm hay tinh chỉnh tham số. Giữ B2 làm mốc so sánh. Chưa chấm điểm Test.

## Tái lập và kiểm tra kết quả

[Chương trình Ngày 8](../../src/fraud_detection/day08.py) cần hai CSV huấn luyện IEEE-CIS trong `data/raw/` hoặc Parquet Ngày 1 đã kiểm tra mã băm trong `data/interim/`. Lịch sử được tính lại từ đầu đến hết Calibration. Nếu có `features.parquet` của Ngày 7, chương trình còn đối chiếu từng dòng Train và Calibration với bảng đó.

| Việc | Lệnh hoặc hướng dẫn |
| --- | --- |
| Kiểm thử hai phần | `uv run --locked pytest -q tests/test_leakage.py tests/test_ablation.py` |
| Chạy từ đầu trên Linux | `uv run --locked make reproduce-day08` |
| Chạy từ đầu trên Windows có MinGW | `uv run --locked mingw32-make reproduce-day08` |
| Nạp lại mô hình, kiểm tra dự đoán và chỉ số | `uv run --locked python -X utf8 -m fraud_detection.day08 --verify-only` |
| Chạy trên Kaggle | [Notebook Ngày 8](../../notebooks/07_ablation.ipynb) · [Hướng dẫn](../../notebooks/README.md) |

Kết quả trên máy nằm trong `artifacts/day-08/`. Giữ riêng dữ liệu và mô hình. Để kiểm tra một bản tải từ Kaggle, truyền thêm `--report-dir` trỏ tới thư mục Output.

| Tệp | Nội dung |
| --- | --- |
| `README.md`, `metrics.json` | Kết quả kiểm tra rò rỉ, bảng so sánh, ngưỡng đầy đủ, khoảng tin cậy và mã băm |
| `design.json` | Thứ tự cột gốc, bảng mã Train và các cột thêm cho mỗi cấu hình |
| `models/*.txt` | Bốn mô hình LightGBM |
| `calibration_predictions.parquet` | Hai khóa, nhãn, số tiền và bốn xác suất trên Calibration |
| `ablation.png` | Biểu đồ chi phí và khoảng tin cậy do notebook tạo |

[Kiểm thử quy trình](../../tests/test_ablation.py) xác minh từng nhóm độc lập, từ chối bảng lịch sử lệch dòng, kiểm tra bảng mã và đối chiếu ngưỡng với cách thử trực tiếp. Khi kiểm tra bản chạy thật trên máy, B2 tái lập từng xác suất LightGBM và ngưỡng của Ngày 5. Phép tính độc lập theo từng giao dịch xác nhận các mức chi phí và khoảng phân vị.
