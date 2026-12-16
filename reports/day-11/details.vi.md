# Ngày 11 · Ngưỡng chặn theo giá trị giao dịch

[Trang dự án](../../README.md) · [Hiệu chỉnh xác suất](../day-10/README.md)

**M3 giảm 1.032,00 USD chi phí ước tính (0,86%) trên 35.433 giao dịch được chấm.** M3 chặn nhầm ít hơn 62 giao dịch nhưng bỏ lọt thêm 11 ca gian lận. Chi phí tăng ở lượt cuối và khoảng bootstrap 95% chứa 0. Chưa đủ bằng chứng để kết luận M3 tiết kiệm hơn trên dữ liệu mới.

## Phần 1 · Quyết định cho một giao dịch hoặc cả lô

[Bộ quyết định](../../app/decision_engine.py) nhận xác suất gian lận `p` và giá trị giao dịch `A` theo USD. Theo [cấu hình](../../config.yaml), dự đoán đúng có chi phí bằng 0. Duyệt nhầm một giao dịch gian lận mất `A`. Chặn nhầm một giao dịch hợp lệ mất `5 + 0,15 × A`.

- Chi phí kỳ vọng nếu duyệt bằng `p × A`.
- Chi phí kỳ vọng nếu chặn bằng `(1 − p) × (5 + 0,15 × A)`.
- M3 chọn `BLOCK` khi `p ≥ p*(A) = (5 + 0,15 × A) / (5 + 1,15 × A)`. Còn lại chọn `APPROVE`. Khi hai chi phí bằng nhau, quy ước chặn giống M2.

Với cùng xác suất 20%, giao dịch 10 USD được duyệt còn giao dịch 2.000 USD bị chặn. Khi giá trị giao dịch tăng, tổn thất do bỏ lọt tăng nhanh hơn chi phí chặn nhầm.

## Phần 2 · Kiểm thử công thức

[Kiểm thử đơn vị](../../tests/test_decision_engine.py) đối chiếu ngưỡng với phân số chính xác và kiểm tra cả điểm bằng ngưỡng lẫn số thực liền dưới. Với 10 USD, ngưỡng là `6,5 / 16,5 ≈ 39,39%`. Với 2.000 USD, ngưỡng là `305 / 2.305 ≈ 13,23%`. Với 0 USD, ngưỡng bằng 1.

Kiểm thử còn so sánh trực tiếp hai chi phí kỳ vọng khi thay tham số, từ chối số tiền âm, xác suất ngoài miền, giá trị không hữu hạn, lô lệch kích thước và cấu hình không áp dụng được công thức.

## Phần 3 · Khóa ngưỡng M2 trước khi chấm

Kết quả lấy từ `make reproduce` với GPU RTX 3050 và đầu ra LightGBM phiên 14. [Chương trình Ngày 11](../../app/day11.py) kiểm tra mã băm của nguồn, sau đó tái lập đúng ba lượt Platt trên GPU. Mỗi lượt chỉ học từ những giao dịch trước giây bắt đầu khối chấm. Dãy xác suất ngoài mẫu phải khớp SHA-256 của cột `platt` phiên 16 sau khi làm tròn đến 10 chữ số thập phân. Mọi quyết định và phép cộng chi phí đều giữ độ chính xác đầy đủ.

1. **Chọn M2.** Dùng bộ Platt lượt đầu để biến đổi điểm trên chính 23.621 dòng lịch sử ban đầu. [Tìm ngưỡng](../../src/fraud_detection/threshold.py) có tổng chi phí nhỏ nhất trên phần này, giữ nguyên các nhóm điểm bằng nhau. Nếu bằng chi phí, ưu tiên chặn ít hơn. Khóa ngưỡng **16,27014312%** cho cả ba lượt. Không dùng lại ngưỡng của Ngày 9 đã tối ưu trên toàn bộ Calibration.
2. **Chạy M3.** Tính ngưỡng và hành động trên cả 59.054 giao dịch Calibration. Ngưỡng M3 cao hơn M2 khi giá trị giao dịch dưới khoảng 112,82 USD và thấp hơn M2 khi vượt mốc này.
3. **So sánh.** Loại 23.621 dòng lịch sử khỏi mọi số đo. Hai chính sách nhận cùng xác suất Platt của cùng 35.433 giao dịch, gồm 1.276 ca gian lận. Mỗi dòng chỉ được chấm một lần. Bộ Platt cuối học trên toàn bộ Calibration không tham gia. Không đọc dự đoán hay nhãn Test.

## Phần 4 · Chi phí và sai sót

| Chỉ số trên Calibration | M2 cố định | M3 theo số tiền |
| --- | ---: | ---: |
| Tổng giao dịch bị chặn | 1.236 | 1.163 |
| Chặn đúng gian lận (TP) | 677 | 666 |
| Chặn nhầm giao dịch hợp lệ (FP) | 559 | 497 |
| Bỏ lọt gian lận (FN) | 599 | 610 |
| Duyệt đúng giao dịch hợp lệ (TN) | 33.598 | 33.660 |
| Tỷ lệ phát hiện gian lận | 53,06% | 52,19% |
| Tỷ lệ chặn nhầm | 1,64% | 1,46% |
| Chi phí chặn nhầm (USD) | 20.058,83 | 23.578,25 |
| Chi phí bỏ lọt (USD) | 100.522,68 | 95.971,26 |
| **Tổng chi phí (USD)** | **120.581,51** | **119.549,51** |

![Ngưỡng chặn và chi phí của hai chính sách trên cùng tập giao dịch](decisions.png)

M3 chuyển 137 giao dịch từ chặn sang duyệt và 64 giao dịch từ duyệt sang chặn. Các ca gian lận bị bỏ lọt có tổng giá trị thấp hơn 4.551,42 USD dù số ca tăng. Chi phí chặn nhầm tăng 3.519,42 USD dù số lần giảm. Đây là lý do cần xem cả giá trị giao dịch và số lỗi. Chi phí tính theo ma trận giả định và nhãn quan sát được, chưa đo được tổn thất kinh doanh thực tế.

Hai chính sách có cùng điểm dự đoán nên các chỉ số xếp hạng như PR-AUC không phân biệt được chúng. Tỷ lệ phát hiện ở đây đo tại ngưỡng hành động của mỗi chính sách. Hai tỷ lệ chặn nhầm khác nhau, vì vậy đây cũng không phải phép so sánh ở cùng FPR.

## Phần 5 · Mức ổn định theo thời gian

Số dương ở cột cuối nghĩa là M3 giảm chi phí. Các dòng được làm tròn riêng sau khi cộng.

| Lượt | Giao dịch | Gian lận | M2 (USD) | M3 (USD) | M2 − M3 (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.811 | 446 | 38.641,09 | 37.710,78 | +930,31 |
| 2 | 11.811 | 469 | 43.653,24 | 42.455,98 | +1.197,26 |
| 3 | 11.811 | 361 | 38.287,17 | 39.382,75 | −1.095,57 |

[Bootstrap cặp](../../src/fraud_detection/bootstrap.py) lấy 5.000 mẫu với seed 42 từ 14 khối 24 giờ, kể cả khối cuối chưa đủ ngày. Mỗi lần lấy cùng khối cho cả hai chính sách và quy đổi về 35.433 giao dịch. Các khoảng giữ nguyên mô hình, phương pháp hiệu chỉnh và quyết định.

| Xác suất đầu vào | Ngưỡng M2 | M2 (USD) | M3 (USD) | M2 − M3 (USD) | Khoảng 95% (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Platt đã chọn ở Ngày 10 | 16,27014312% | 120.581,51 | 119.549,51 | +1.032,00 | −1.833,25 đến +4.345,32 |
| Điểm thô đối chứng | 16,27960708% | 120.270,07 | 118.526,90 | +1.743,17 | −1.714,77 đến +5.336,62 |

Điểm thô dùng ngưỡng riêng chọn theo cùng quy trình trên 23.621 dòng đầu. Giữ Platt làm phân tích chính như đã định ở Ngày 10. Không đổi cách hiệu chỉnh theo kết quả chi phí vừa quan sát.

**Giới hạn.** Platt được chọn theo Brier trên chính các khối Calibration này. Dù xác suất từng dòng được tính ngoài mẫu, việc chọn phương pháp vẫn dùng thông tin từ các khối chấm. Ngoài ra, thí nghiệm giả định đã có nhãn các khối trước khi cập nhật Platt. Calibration ngắn hơn độ trễ nhãn 30 ngày trong kịch bản giám sát. Cần giữ riêng Test để đánh giá cuối vào Ngày 13.

## Phần 6 · Tái lập và kiểm tra

Mở [notebook Ngày 11](../../notebooks/10_decision_engine.ipynb) theo [hướng dẫn Kaggle](../../notebooks/README.md). Nếu chạy trên máy, đặt `locked_params.json` và `calibration_predictions.parquet` của phiên GPU 14 trong `artifacts/day-09-gpu/`. Dùng GPU OpenCL hỗ trợ FP64 để học Platt. Trên Windows với MinGW, thay `make` bằng `mingw32-make`.

```powershell
uv sync --locked
uv run --locked make reproduce-day11
uv run --locked python -X utf8 -m app.day11 --verify-only
uv run --locked pytest -q tests/test_decision_engine.py tests/test_day11.py
```

Để dùng thư mục riêng, đặt `DAY09_DIR` và `REPORT_DIR` cho Make, truyền `--day09-dir` và `--report-dir` tương ứng khi kiểm tra. Chế độ `--verify-only` dùng lại ba bộ tham số, kiểm tra điều kiện tối ưu, tái tính các quyết định và đối chiếu kết quả. [Kiểm thử quy trình](../../tests/test_day11.py) kiểm tra phạm vi học, đổi nhãn trong khối chấm và phát hiện thay đổi tệp.

| Tệp trong `artifacts/day-11/` | Nội dung |
| --- | --- |
| `README.md`, `decisions.png` | Bảng tổng hợp và đồ thị ngưỡng, chi phí |
| `metrics.json` | Nguồn, mô hình từng lượt, ngưỡng, chi phí và khoảng bootstrap |
| `decisions.parquet` | Bảng riêng tư chỉ chứa các dòng được chấm, có xác suất, ngưỡng M3, hành động và chi phí của cả hai cách |
