# Ngày 4 · So sánh XGBoost và LightGBM

[Trang dự án](../../README.md) · [Phân tập theo thời gian](../day-02/README.md) · [Cấu hình](../../config.yaml)

## Cách đánh giá

[Hàm đánh giá](../../src/fraud_detection/evaluate.py) nhận nhãn, xác suất và số tiền của từng giao dịch. Tất cả thống kê mô hình trong báo cáo dùng **Calibration**. Không chọn ngưỡng tối ưu trong bước này.

| Phép đo | Cách tính |
| --- | --- |
| PR-AUC | Diện tích hình thang dưới đường precision–recall. Báo cáo thêm Average Precision (AP) để phân biệt hai cách tính. |
| Recall tại FPR giới hạn | Lấy recall cao nhất trong các điểm ROC thực sự đạt được với FPR không vượt mức đặt trước. Giữ cả nhóm đồng điểm và ưu tiên FPR nhỏ hơn nếu cùng recall. |
| Brier | Trung bình bình phương chênh lệch giữa xác suất và nhãn nhị phân. Giá trị thấp hơn tốt hơn. |
| Tổng thiệt hại | Cộng chi phí từng quyết định theo ma trận trong cấu hình. Không làm tròn theo giao dịch. |

Quy ước gian lận là lớp dương. B0 và B1 chặn khi xác suất **từ 0,5 trở lên**. Với số tiền giao dịch `A`, một lần bỏ sót tốn `A`, một lần chặn nhầm tốn `5 + 0,15 × A`. Dự đoán đúng có chi phí bằng 0. Đơn vị USD và các chi phí là giả định mô phỏng của dự án.

Kế hoạch chưa chỉ định mức FPR. Đã đặt trước **1%** cho cả hai mô hình. Đây là chỉ số so sánh khả năng xếp hạng. Bảng thiệt hại, số lần bỏ sót và số lần chặn nhầm vẫn dùng ngưỡng 0,5.

[Kiểm thử phép đo](../../tests/test_evaluate.py) đã kiểm tra trường hợp xác suất bằng ngưỡng, các điểm số bằng nhau, giới hạn FPR, cả bốn loại quyết định và đầu vào không hợp lệ. Chạy lại bằng `uv run --locked pytest -q tests/test_evaluate.py`.

## B0 · XGBoost và B1 · LightGBM

[Mã huấn luyện](../../src/fraud_detection/baselines.py) dùng 413.378 giao dịch Train. Cả hai mô hình nhận cùng 432 đặc trưng gốc, gồm thời điểm và số tiền giao dịch. Loại bỏ mã giao dịch, nhãn, UID, tên tập và mốc thời gian giả lập. Chưa thêm lịch sử giao dịch.

Mỗi cột trong 31 cột chữ có một bảng mã số nguyên theo thứ tự từ điển, chỉ học từ các giá trị xuất hiện trong Train. Giá trị thiếu hoặc chưa gặp được đưa về `NaN`. Cây có thể chia theo thứ tự mã này dù thứ tự đó không có ý nghĩa nghiệp vụ. Đây là một hạn chế của cách mã hóa ban đầu.

- B0 dùng XGBoost 3.4.1 với tham số mặc định, đặt seed 42 và 4 luồng CPU.
- B1 dùng LightGBM 4.7.0 với tham số mặc định, cùng seed và số luồng, tắt thông báo huấn luyện.

Không dùng Calibration để dừng sớm hoặc tinh chỉnh mô hình. [Kiểm thử mô hình](../../tests/test_baselines.py) kiểm tra bảng mã, thứ tự thời gian, dữ liệu Test giả lập bị thay đổi, nạp lại cả hai mô hình và phát hiện bảng dự đoán bị sửa.

## Kết quả trên Calibration

Bản đối chiếu từ `make reproduce` trên máy cá nhân có **59.054 giao dịch**, trong đó **2.061 giao dịch gian lận**. Chưa dự đoán hoặc đánh giá trên Test.

| Mô hình | PR-AUC | AP | Brier | Recall khi FPR ≤ 1% | FPR đạt được |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 · XGBoost | 0,592373 | 0,592437 | 0,020695 | 48,71% | 0,9843% |
| B1 · LightGBM | 0,597552 | 0,597614 | 0,020389 | 50,56% | 0,9949% |

### Quyết định tại ngưỡng 0,5

| Mô hình | Chặn đúng | Chặn nhầm | Bỏ sót | Cho qua đúng | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 838 | 209 | 1.223 | 56.784 | 40,66% | 0,3667% |
| B1 | 798 | 165 | 1.263 | 56.828 | 38,72% | 0,2895% |

| Mô hình | Chặn nhầm (USD) | Bỏ sót (USD) | Tổng thiệt hại mô phỏng (USD) |
| --- | ---: | ---: | ---: |
| B0 | 5.500,41 | 236.387,20 | 241.887,60 |
| B1 | 5.794,94 | 232.909,48 | 238.704,42 |

B1 bỏ sót thêm 40 ca nhưng tổng giá trị gian lận bị bỏ sót giảm 3.477,72 USD. B1 cũng chặn nhầm ít hơn 44 giao dịch, song chi phí chặn nhầm tăng 294,53 USD do giá trị các giao dịch này cao hơn. Tính trước khi làm tròn, tổng thiệt hại của B1 thấp hơn **3.183,18 USD (1,32%)**.

Tại ngưỡng 0,5, B0 bắt được nhiều ca hơn. Khi so sánh dưới cùng giới hạn FPR 1%, B1 có recall cao hơn. Hai phép đo trả lời hai câu hỏi khác nhau. Kết quả chỉ mô tả giai đoạn Calibration, chưa có khoảng tin cậy và chưa cho biết hiệu quả trên dữ liệu tương lai.

## Tái lập và kiểm tra

Từ thư mục gốc, cần hai CSV huấn luyện IEEE-CIS trong `data/raw/` hoặc `data/interim/merged.parquet` khớp SHA-256 Ngày 1. Dùng một trong các lệnh sau tùy môi trường.

| Môi trường | Lệnh tạo lại bảng B0/B1 |
| --- | --- |
| Môi trường Python đã cài theo khóa phiên bản | `make reproduce-day04` |
| Linux dùng uv | `uv run --locked make reproduce-day04` |
| Windows dùng uv và MinGW | `uv run --locked mingw32-make reproduce-day04` |

[Notebook Ngày 4](../../notebooks/03_baselines.ipynb) gọi cùng [quy trình](../../src/fraud_detection/day04.py) trên Kaggle, lưu commit, cấu hình, môi trường và biểu đồ `baselines.png`. Xem [hướng dẫn Kaggle](../../notebooks/README.md).

Trên máy, kết quả nằm trong `artifacts/day-04/`. Giữ riêng các tệp dự đoán, bảng mã và mô hình.

| Tệp | Mục đích |
| --- | --- |
| `README.md`, `metrics.json` | Bảng so sánh, số liệu chưa làm tròn, phiên bản và mã băm |
| `B0.ubj`, `B1.txt`, `features.json` | Nạp lại mô hình với đúng thứ tự cột và bảng mã Train |
| `calibration_predictions.parquet` | Khóa, nhãn, số tiền và hai xác suất của từng giao dịch Calibration |

Để kiểm tra mà không huấn luyện lại, chạy `uv run --locked python -X utf8 src/evaluate.py --report-dir artifacts/day-04`. [Lệnh kiểm tra](../../src/evaluate.py) đối chiếu mã băm, cấu hình, phân tập, từng khóa giao dịch, nhãn và số tiền với bảng gốc rồi tính lại các chỉ số. Với bản tải từ Kaggle, thay đường dẫn sau `--report-dir` bằng thư mục Output tương ứng.
