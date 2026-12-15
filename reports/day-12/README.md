# Ngày 12 · Ba hành động và độ nhạy của chi phí

[Trang dự án](../../README.md) · [Ngưỡng động Ngày 11](../day-11/README.md)

**M4 giảm 44.700,70 USD chi phí mô phỏng so với M3 (37,39%)** khi yêu cầu xác thực 12,86% số giao dịch. Dưới đây là cách tính và những điều kiện có thể làm kết luận thay đổi. [Báo cáo độ nhạy](../sensitivity.md) có toàn bộ 27 kịch bản, chi phí từng lượt và khoảng bootstrap.

## Phần 1 · Chi phí của ba hành động

**STEP_UP là mô phỏng.** Dữ liệu IEEE-CIS có nhãn gian lận, không có kết quả xác thực bổ sung. [Cấu hình](../../config.yaml) đặt phí mỗi lần xác thực `c_su = 1 USD`, tỷ lệ ngăn được gian lận trong nhóm xác thực `r = 70%` và tỷ lệ khách hợp lệ bỏ giao dịch khi phải xác thực `a = 5%`. Đây là kịch bản giả định trước khi chạy, chưa được đo trên khách hàng.

Với số tiền `A`, xác suất gian lận `p` và chi phí chặn nhầm `F = base + margin × A`, [bộ quyết định](../../app/decision_engine.py) tính ba chi phí kỳ vọng theo USD.

| Hành động | Chi phí dùng để quyết định |
| --- | --- |
| APPROVE · Duyệt | `p × A` |
| BLOCK · Chặn | `(1 − p) × F` |
| STEP_UP · Yêu cầu xác thực | `c_su + p × (1 − r) × A + (1 − p) × a × F` |

M4 chỉ yêu cầu xác thực khi chi phí này thấp hơn cả duyệt lẫn chặn. Nếu bằng nhau, giữ quyết định M3. Tất cả lượt xác thực đều chịu phí. Giả định khách hợp lệ bỏ giao dịch gây thiệt hại bằng một lần chặn nhầm.

[Kiểm thử](../../tests/test_step_up.py) kiểm tra ba vùng quyết định, xác suất 0 và 1, giao dịch 0 USD, chi phí bằng nhau, xác thực hoàn hảo hoặc vô ích, dữ liệu lệch kích thước và tham số sai miền.

## Phần 2 · So sánh trên cùng giao dịch

Kết quả lấy từ `make reproduce` với GPU RTX 3050 và điểm LightGBM phiên 14. [Chương trình Ngày 12](../../app/day12.py) tái lập ba lượt Platt trên GPU, xác minh dãy xác suất với phiên 16 và dùng cùng cách chia của Ngày 11. M2 khóa một ngưỡng cho mỗi cặp phí chặn nhầm và tỷ lệ theo số tiền trên 23.621 dòng đầu. M3 và M4 áp dụng công thức theo số tiền. Mỗi lượt học Platt từ lịch sử trước khối được chấm.

Cả ba chính sách dùng chung 35.433 giao dịch tiếp theo với 1.276 nhãn gian lận. [Bước chấm](../../src/fraud_detection/sensitivity.py) tách khỏi quyết định. Nếu giao dịch bị yêu cầu xác thực là gian lận, chi phí mô phỏng bằng `c_su + (1 − r) × A`. Nếu hợp lệ, chi phí bằng `c_su + a × F`. Cách này tránh chấm M4 bằng chính xác suất đã dùng để chọn hành động.

| Chính sách ở kịch bản cơ sở | Chi phí (USD) |
| --- | ---: |
| M2 · Ngưỡng cố định 16,27% | 120.581,51 |
| M3 · Ngưỡng theo số tiền | 119.549,51 |
| M4 · Thêm xác thực | 74.848,81 |

M4 duyệt trực tiếp 30.198 giao dịch, chặn 677 và yêu cầu xác thực 4.558. Trong nhóm xác thực có **4.096 giao dịch hợp lệ và 462 giao dịch gian lận**. Chưa thể tính số gian lận thật sự bị ngăn hay tỷ lệ khách thực sự bỏ cuộc. So sánh này giả định đủ khả năng xử lý mọi yêu cầu xác thực.

## Phần 3 · Độ nhạy và giới hạn

![Chi phí M3 trừ M4 khi tính lại và giữ nguyên hành động](../sensitivity.png)

Lưới gồm ba mức phí chặn nhầm 2, 5, 10 USD, ba tỷ lệ 10%, 15%, 20% và ba mức hiệu quả xác thực 50%, 70%, 90%. Giữ phí xác thực và tỷ lệ khách bỏ cuộc ở mức cơ sở.

- Khi tính lại hành động cho từng kịch bản, chi phí M4 thấp hơn M3 từ **13.420,58 đến 73.207,03 USD**. Khối lượng xác thực dao động từ 2.734 đến 7.012 giao dịch.
- Khi giữ nguyên hành động cơ sở rồi thay giả định lúc chấm, mức giảm từ **19.754,46 đến 69.925,34 USD**. Mỗi cột so sánh M3 và M4 dưới cùng bộ chi phí. Mức giảm lớn hơn trong một cột không đồng nghĩa chính sách M4 của cột đó rẻ hơn, vì chi phí đối chứng M3 cũng thay đổi.
- Giữ nguyên hành động cơ sở và chỉ thay một tham số mỗi lần, M3 có lợi hơn nếu hiệu quả xác thực thấp hơn khoảng **29,89%**, tỷ lệ khách bỏ cuộc vượt **26,21%** hoặc phí mỗi lượt vượt **10,81 USD**. Các mốc là kết quả phân tích trên Calibration, không dùng để chọn lại tham số.

Khoảng bootstrap cặp 95% cho mức giảm ở kịch bản cơ sở là **31.156,55 đến 57.474,69 USD** với 5.000 lần lấy mẫu từ 14 khối 24 giờ. Khoảng này phản ánh biến động giữa các khối khi giữ cố định các giả định. Nó chưa bao gồm sai số do không biết hiệu quả xác thực thực tế. Platt đã được chọn trên cùng Calibration, giả định có nhãn của các khối trước. Chưa mô phỏng nhãn trễ 30 ngày và chưa chấm Test.

## Phần 4 · Tái lập và kiểm tra

Chạy [notebook Ngày 12](../../notebooks/11_sensitivity.ipynb) theo [hướng dẫn Kaggle](../../notebooks/README.md). Trên máy có GPU OpenCL hỗ trợ FP64, đặt `calibration_predictions.parquet` và `locked_params.json` của phiên GPU 14 trong `artifacts/day-09-gpu/`. Dùng MinGW trên Windows thì thay `make` bằng `mingw32-make`.

```powershell
uv sync --locked
uv run --locked make reproduce-day12
uv run --locked python -X utf8 -m app.day12 --verify-only
uv run --locked pytest -q tests/test_step_up.py tests/test_day12.py
```

Đổi thư mục bằng `DAY09_DIR`, `REPORT_DIR` cho Make và `--day09-dir`, `--report-dir` cho lệnh kiểm tra. Chế độ `--verify-only` dùng lại tham số từng lượt, kiểm tra mã băm và đối chiếu lại các quyết định, bảng chi phí và báo cáo. [Kiểm thử quy trình](../../tests/test_day12.py) bao gồm thay nhãn tương lai, kịch bản M4 đắt hơn M3, các điểm hòa vốn và sửa tệp kết quả.

| Tệp trong `artifacts/day-12/` | Nội dung |
| --- | --- |
| `README.md`, `sensitivity.md`, `sensitivity.png` | Báo cáo và hình tổng hợp |
| `sensitivity.csv` | 27 kịch bản với cả hai cách chấm |
| `metrics.json` | Tham số Platt từng lượt, giả định, chi phí thành phần và khoảng bootstrap |
| `decisions.parquet` | Dự đoán, hành động và chi phí từng giao dịch ở kịch bản cơ sở. Giữ riêng tư |
