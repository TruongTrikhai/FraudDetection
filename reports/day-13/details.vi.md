# Ngày 13 · Đánh giá cuối trên Test theo thời gian

[Trang dự án](../../README.md) · [Chọn mô hình](../day-09/README.md) · [Hiệu chỉnh](../day-10/README.md) · [Ngưỡng](../day-11/README.md) · [Độ nhạy](../sensitivity.md)

**Kết quả ngày 15/12/2026.** Trên 118.108 giao dịch Test, M4 có chi phí mô phỏng thấp hơn B2 **162.636,81 USD (37,15%)**. Trong nhóm chỉ duyệt hoặc chặn, M3 có chi phí thấp nhất, thấp hơn B2 **20.795,82 USD (4,75%)**. Chưa đủ bằng chứng để kết luận M3 rẻ hơn M2.

[Bảng đầy đủ từ Kaggle](results.md) · [Dữ liệu tổng hợp](metrics.json) · [Notebook](../../notebooks/12_final_evaluation.ipynb)

## Phần 1 · Quy tắc chốt trước khi mở Test

Dùng đúng một lần đánh giá trên phần cuối theo thời gian của dữ liệu huấn luyện IEEE-CIS. Tập này có nhãn và khác với tập nộp bài Kaggle. Giữ nguyên mốc chia Ngày 2. Mọi chính sách dùng cùng dòng, số tiền, nhãn và ma trận chi phí. Không tối ưu tham số hay ngưỡng trên Test.

| Mã | Điểm đầu vào | Quy tắc đã chọn |
| --- | --- | --- |
| B0 | XGBoost mặc định, học trên Train bằng CUDA | Chặn từ 0,5 |
| B1 | LightGBM mặc định, mô hình B2 phiên GPU 14 | Chặn từ 0,5 |
| B2 | Cùng điểm với B1 | Ngưỡng 0,12451024 chọn trên toàn bộ Calibration ở phiên 14 |
| M0 | LightGBM lần thử 15 phiên GPU 14 | Chặn từ 0,5 để đối chiếu với B1 |
| M1 | Cùng điểm với M0 | Ngưỡng 0,09126032 chọn trên toàn bộ Calibration ở phiên 14 |
| M2 | M1 qua Platt cuối của phiên 16 | Giữ ngưỡng 0,16270143 của Ngày 11 |
| M3 | Cùng xác suất với M2 | Ngưỡng theo số tiền của Ngày 11 |
| M4 | Cùng xác suất với M2 | Duyệt, xác thực hoặc chặn theo kịch bản cơ sở Ngày 12 |

Kế hoạch chưa đặt tên cho hai bước dùng điểm thô của mô hình đã tinh chỉnh. Dùng M0 và M1 như trên để tách tác động của đổi mô hình và đổi ngưỡng. Ngày 8 và 9 đã chọn giữ 432 cột gốc. Mọi bộ mã hóa chỉ học từ Train. B2 là mốc GPU của Ngày 9. Phiên CPU trước đó dùng một mô hình khác.

M2 giữ ngưỡng học từ 23.621 dòng đầu của Calibration với Platt lượt đầu. Khi dự đoán giao dịch sau Calibration, M2 đến M4 dùng chung bộ Platt cuối học từ 59.054 dòng. So sánh M1 với M2 thay cả cách hiệu chỉnh và ngưỡng. Không thể quy riêng chênh lệch chi phí cho Platt.

**So sánh chính** là chi phí B2 trừ M4, theo USD. M3 trừ M4 tách phần đóng góp của xác thực. Mỗi lần xác thực tốn 1 USD, giả định ngăn 70% giao dịch gian lận và khiến 5% khách hợp lệ trong nhóm xác thực bỏ giao dịch. IEEE-CIS không có kết quả xác thực. M4 là mô phỏng.

Mỗi lần bootstrap lấy cùng khối thời gian cho hai chính sách. Dùng 5.000 lần lấy mẫu, khối 24 giờ, seed 42, khoảng phân vị 95% và quy đổi về số giao dịch gốc. Khối cuối có thể thiếu giờ. Khoảng chỉ phản ánh biến động giữa các khối, chưa tính bất định khi huấn luyện hoặc thay giả định xác thực.

**Đối chiếu Ngày 20.** Chi phí B2 là 437.757,02 USD với khoảng 95% từ 403.221,76 đến 473.182,66 USD. Khi so cùng chính sách trên cùng mẫu, B2 trừ B2 luôn bằng 0. Bảng [kết quả](results.md) hiển thị rõ hai khoảng riêng. Đã sửa cận dưới B2 trừ M0 trong README chính thành −73.795,11 USD theo [số liệu gốc](metrics.json). Mọi thay đổi đều dùng số liệu tổng hợp có sẵn.

## Phần 2 · Thực hiện trên Kaggle

[Chương trình đánh giá](../../app/day13.py) kiểm tra tệp cấu hình và mã băm của ba tệp mô hình. Bộ mã hóa tạo từ 413.378 giao dịch Train khớp mã băm phiên 14. B0 được học mới bằng CUDA trên Tesla T4. Kiểm tra cả 59.054 dòng Calibration trước khi mở Test. Điểm của hai LightGBM khớp phiên 14 sau khi làm tròn đến chín chữ số thập phân để kiểm tra. Khi ra quyết định vẫn dùng đủ độ chính xác.

Phiên 20 dừng ở kiểm thử giả lập do cấu hình hiển thị Matplotlib. Phiên 21 đặt `MPLBACKEND=Agg` cho bước kiểm thử và chạy thành công. Mã đánh giá, trọng số, ngưỡng và giả định chi phí giữ nguyên.

Chương trình tạo tệp đánh dấu độc quyền `test.started` trước khi đọc đặc trưng Test. Ba mô hình phân loại mỗi mô hình dự đoán một lần cho cả tập. Các cấu hình dùng chung điểm lấy lại cùng mảng xác suất. Tệp `actions.parquet` ghi tám cột hành động trước khi chương trình lấy nhãn. [Bước chấm](../../src/fraud_detection/final_eval.py) yêu cầu khớp thứ tự, thời gian và mã của mọi giao dịch. Cả tám cấu hình có 118.108 dòng, 4.064 ca gian lận và 114.044 giao dịch hợp lệ.

## Phần 3 · So sánh chi phí và hành động

![Chi phí và độ bất định so với B2 trên Test](ablation.png)

| So sánh | Mức giảm (USD) | Khoảng bootstrap 95% (USD) |
| --- | ---: | ---: |
| B2 sang M4, gồm xác thực mô phỏng | 162.636,81 | 142.526,60 đến 183.373,93 |
| B2 sang M3, chỉ duyệt hoặc chặn | 20.795,82 | 9.362,66 đến 32.105,32 |
| M2 sang M3, thay ngưỡng | 713,08 | −9.787,41 đến 13.029,69 |
| M3 sang M4, thêm xác thực | 141.840,99 | 120.720,13 đến 163.589,10 |

**M3 so với B2.** M3 chặn nhầm 2.744 giao dịch thay vì 3.858. Số ca bỏ lọt tăng từ 1.844 lên 1.993, nhưng tổng giá trị gian lận bị bỏ lọt giảm từ 299.638,54 xuống 296.021,21 USD. Chi phí chặn nhầm giảm từ 138.118,48 xuống 120.939,99 USD. Recall tại ngưỡng hành động giảm từ 54,63% xuống 50,96% và FPR giảm từ 3,38% xuống 2,41%. Việc giảm chi phí đi cùng đánh đổi về phát hiện gian lận.

**M3 so với M2.** Hai cách dùng đúng cùng xác suất Platt. Mức giảm 713,08 USD nhỏ so với độ rộng của khoảng ước lượng. Vì vậy, không thể gán toàn bộ chênh lệch B2 và M3 cho ngưỡng động.

**M4 so với M3.** M4 duyệt 97.913, chặn 2.566 và yêu cầu xác thực 17.629 giao dịch (14,93%). Nhóm xác thực có 1.475 nhãn gian lận và 16.154 nhãn hợp lệ. Khoảng 87,21% mức giảm từ B2 sang M4 đến từ bước xác thực mô phỏng. Cần đo hiệu quả và khả năng xử lý yêu cầu xác thực thực tế trước khi dùng mức giảm này để dự báo lợi ích kinh doanh.

| Thành phần chi phí M4 | USD |
| --- | ---: |
| Duyệt trực tiếp giao dịch gian lận | 88.116,60 |
| Chặn trực tiếp giao dịch hợp lệ | 38.042,75 |
| Phí xác thực | 17.629,00 |
| Gian lận qua được xác thực, mô phỏng | 92.587,08 |
| Khách hợp lệ bỏ giao dịch, mô phỏng | 38.744,78 |
| **Tổng** | **275.120,21** |

Các khoảng tính theo từng so sánh trên 42 khối, gồm khối cuối 2.362 giao dịch. Chúng dùng cùng mẫu theo cặp và không phải khoảng đồng thời cho tất cả cấu hình. [Phân tích 27 kịch bản](../sensitivity.md) chỉ dùng Calibration. Không tìm lại kịch bản có lợi trên Test.

## Phần 4 · Chất lượng dự đoán

LightGBM tinh chỉnh có PR-AUC 0,509266 so với 0,495468 của LightGBM mặc định. Tuy vậy M1 tốn thêm 7.396,36 USD so với B2. Ngưỡng M1 phát hiện thêm 280 ca nhưng chặn nhầm thêm 1.508 giao dịch.

Platt là phép biến đổi đơn điệu nên giữ PR-AUC 0,509266 và Recall 42,08% tại FPR ≤ 1%. Brier trên Test tăng từ 0,022758 lên 0,023089. Không thay bộ hiệu chỉnh sau khi thấy kết quả. Recall tại giới hạn FPR mô tả đường ROC. Các ngưỡng hành động đã khóa có thể vượt FPR 1%. Xem [bảng hành động và chỉ số xếp hạng](results.md).

## Phần 5 · Xác minh mà không chạy lại Test

Chạy các lệnh sau từ thư mục gốc. Với MinGW trên Windows, dùng `mingw32-make`.

```powershell
uv sync --locked
uv run --locked pytest -q
uv run --locked make reproduce
```

Sau khi công bố, lệnh Make dựng lại báo cáo và biểu đồ trong `artifacts/day-13/` từ [metrics.json](metrics.json). GitHub chỉ lưu số liệu tổng hợp, mã nguồn và tài liệu. Nếu có thư mục Output riêng tư phiên 21, kiểm tra tính toàn vẹn bằng lệnh sau.

```powershell
uv run --locked python -X utf8 -m app.day13 --verify-only --report-dir artifacts/kaggle/output-v21
```

[Kiểm thử](../../tests/test_day13.py) mô phỏng lỗi gián đoạn, yêu cầu chấm lần hai, thay đổi nhãn và sửa tệp. Sau khi tải Output, đã kiểm tra SHA-256 của các tệp, tổng chi phí thành phần, số lượng hành động và chênh lệch từng cặp. Bản Markdown ban đầu khớp từng byte với bản Kaggle. Từ Ngày 20, kiểm thử đối chiếu cả tám dòng trong README với bảng được dựng từ các thống kê đã khóa.

Nguồn chạy phiên 21 gồm commit gốc `1e55f4ccc931ce62ac9dda2ee525ad55cd4e4713` và bản thay đổi sáu tệp có SHA-256 `d5e8af7a86b0220b6c4e804b71c74669d36800a6759e004d738296f3b663b090`. Mã băm này được kiểm tra trước khi chạy. [Hướng dẫn notebook](../../notebooks/README.md) mô tả cách tách lần đánh giá khỏi việc dựng lại báo cáo.
