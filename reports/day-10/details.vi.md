# Ngày 10 · Hiệu chỉnh xác suất gian lận

[Trang dự án](../../README.md) · [Mô hình Ngày 9](../day-09/README.md)

**Chọn Platt cho Ngày 11 theo Brier.** Trên 35.433 giao dịch được chấm, Brier giảm khoảng 0,35% so với điểm thô. Mức cải thiện còn nhỏ, khoảng bất định chứa 0 và ECE với 10 khoảng tăng. Giữ điểm thô làm đối chứng.

## Phần 1 · Dữ liệu và tiêu chí chọn

Giữ nguyên LightGBM lần thử 15 của phiên GPU 14. Chỉ dùng điểm thô ở cột `lightgbm` và nhãn trong Calibration. Kiểm tra SHA-256 của dãy điểm, khóa giao dịch, số tiền và nhãn trước khi chia. Không huấn luyện lại mô hình phân loại, không đánh giá Test.

Chia Calibration theo thứ tự thời gian. Phần đầu chiếm khoảng 40% và được dùng làm lịch sử ban đầu. Ba lượt tiếp theo lần lượt đánh giá các khối 40–60%, 60–80% và 80–100%. Mỗi lượt chỉ học trên toàn bộ phần đứng trước khối đang chấm. Mốc chia dịch về đầu giây để không cắt một nhóm giao dịch cùng giây. Mỗi giao dịch được chấm đúng một lần, trên cùng các dòng cho cả ba phương án.

Xếp hạng theo Brier gộp trên các dòng được chấm. Brier là trung bình bình phương chênh lệch giữa xác suất và nhãn. Khi bằng Brier, ưu tiên ECE thấp hơn, sau đó ưu tiên điểm thô, Platt rồi Isotonic. Cho phép giữ nguyên điểm thô nếu không có cải thiện. Chỉ sau khi chọn mới học lại phương án thắng trên toàn bộ Calibration để lưu cho dữ liệu về sau.

Đây là thí nghiệm ngoại tuyến giả định có nhãn của các khối trước. Calibration ngắn hơn độ trễ nhãn 30 ngày trong kịch bản giám sát. Kết quả chưa mô phỏng được việc cập nhật trực tuyến với nhãn trễ.

## Phần 2 · Học và kiểm tra hai bộ hiệu chỉnh

[Mã OpenCL](../../src/fraud_detection/calibration_gpu.py) dùng số thực 64 bit trên GPU. Platt học hàm `sigmoid(a × logit(p) + b)` với đích được làm trơn theo số mẫu mỗi lớp. Trước khi lấy logit, giới hạn điểm thô trong đoạn từ 10⁻¹² đến 1 − 10⁻¹². Isotonic gộp các điểm trùng nhau, sau đó gộp các nhóm kề nhau vi phạm thứ tự không giảm bằng thuật toán PAVA. Nội suy tuyến tính giữa các nút và giữ giá trị biên khi điểm nằm ngoài miền đã học.

[Bước kiểm tra](../../src/fraud_detection/calibration.py) tính lại đạo hàm hàm mất mát của Platt và các tổng phần dư tích lũy tại từng điểm phân biệt của Isotonic. [Kiểm thử](../../tests/test_calibration.py) bao gồm đổi nhãn ở khối cuối, điểm trùng, điểm đúng biên, khoảng rỗng và tệp kết quả bị sửa.

### Kết quả theo thời gian

Kết quả dưới đây lấy từ `make reproduce` trên GPU RTX 3050 với dữ liệu phiên 14. Trong 59.054 giao dịch Calibration, 23.621 giao dịch đầu chỉ dùng làm lịch sử khởi tạo. Ba khối chấm có tổng cộng 1.276 ca gian lận.

| Lượt | Dòng học | Dòng chấm | Gian lận | Brier thô | Brier Platt | Brier Isotonic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 23.621 | 11.811 | 446 | **0,02242701** | 0,02263800 | 0,02278709 |
| 2 | 35.432 | 11.811 | 469 | 0,02403137 | 0,02390914 | **0,02387375** |
| 3 | 47.243 | 11.811 | 361 | 0,01976138 | **0,01944187** | 0,01962509 |

## Phần 3 · Brier, ECE và biểu đồ độ tin cậy

ECE chia xác suất thành các khoảng có độ rộng bằng nhau. Mỗi khoảng đóng bên trái, riêng khoảng cuối gồm cả 1. Trong mỗi khoảng có giao dịch, lấy chênh lệch tuyệt đối giữa xác suất trung bình và tỷ lệ gian lận, sau đó tính trung bình theo trọng số là số dòng. ECE chính dùng 10 khoảng. Hai cột còn lại cho biết kết quả nhạy với số khoảng đến đâu.

| Phương án | Brier ↓ | ECE 10 khoảng ↓ | ECE 20 khoảng ↓ | ECE 50 khoảng ↓ |
| --- | ---: | ---: | ---: | ---: |
| Điểm thô | 0,02207325 | **0,00341410** | **0,00536283** | 0,00696615 |
| Platt | **0,02199634** | 0,00523819 | 0,00588238 | **0,00630880** |
| Isotonic | 0,02209531 | 0,00564514 | 0,00573806 | 0,00682849 |

![Đường hiệu chỉnh và số giao dịch theo khoảng xác suất](reliability.png)

Điểm gần đường chéo cho thấy dự báo sát tỷ lệ thực tế hơn. Cột bên phải dùng thang log vì hầu hết giao dịch tập trung dưới 10%. Trong vùng này, Platt dự báo trung bình 1,16% trong khi tỷ lệ gian lận là 1,46% trên 33.580 giao dịch. Điểm thô dự báo 1,40% so với 1,46% trên 33.555 giao dịch. Đây là một nguyên nhân khiến Platt có ECE 10 khoảng cao hơn dù Brier gộp thấp hơn.

## Phần 4 · Độ bất định và quyết định

[Bootstrap cặp theo thời gian](../../src/fraud_detection/bootstrap.py) lấy 5.000 mẫu từ 14 khối 24 giờ, gồm khối cuối chưa đủ ngày. Giữ nguyên dự đoán và dùng cùng các khối cho từng cặp. Số dương nghĩa là Brier giảm so với điểm thô.

| Phương án | Mức giảm Brier | Khoảng phân vị 95% |
| --- | ---: | ---: |
| Platt | +0,00007692 | −0,00009718 đến +0,00025892 |
| Isotonic | −0,00002205 | −0,00021206 đến +0,00014802 |

Không có phương án dẫn đầu cả ba lượt. Các khoảng trên chưa tính bất định khi học lại mô hình và chọn phương pháp. Vì vậy, Platt là lựa chọn theo quy tắc đã định trước. Chưa thể kết luận Platt sẽ tốt hơn trên giao dịch tương lai hoặc làm giảm chi phí. Không so trực tiếp Brier ở đây với Brier Ngày 9 vốn dùng toàn bộ Calibration.

## Phần 5 · Tái lập và sử dụng kết quả

Chạy [notebook Ngày 10](../../notebooks/09_calibration.ipynb) theo [hướng dẫn Kaggle](../../notebooks/README.md). Trên máy có GPU OpenCL hỗ trợ FP64, đặt `locked_params.json` và `calibration_predictions.parquet` của phiên 14 trong `artifacts/day-09-gpu/`. Lệnh sau chạy từ thư mục gốc. Với MinGW trên Windows, thay `make` bằng `mingw32-make`.

```powershell
uv sync --locked
uv run --locked make reproduce-day10
uv run --locked python -X utf8 -m fraud_detection.day10 --verify-only
uv run --locked pytest -q tests/test_calibration.py
```

Để dùng thư mục nguồn khác, truyền `DAY09_DIR=...` khi chạy Make và `--day09-dir ...` khi kiểm tra. Có thể thêm `--report-dir ...` để kiểm tra bản tải về. Bước kiểm tra nạp lại từng bộ tham số và tính lại điểm, chỉ số và mã băm mà không huấn luyện.

Kaggle phiên 15 dừng khi Matplotlib trong môi trường riêng nhận cấu hình hiển thị của notebook. Lệnh `make reproduce` đặt `MPLBACKEND=Agg` cho tiến trình tạo PNG để tách bước xuất tệp khỏi giao diện notebook.

| Tệp trong Output | Mục đích |
| --- | --- |
| `calibration_oof.parquet` | Dùng cột `platt` cho Ngày 11. Đối chiếu với `raw`, `isotonic` trên cùng giao dịch. Có khóa, số tiền, nhãn và số thứ tự khối chấm. |
| `calibrator.json` | Bộ Platt cuối đã học lại trên 59.054 dòng sau khi chọn. Dùng cho dữ liệu về sau, gắn với mã băm mô hình LightGBM phiên 14. |
| `metrics.json` | Mốc thời gian, tham số từng lượt, Brier, ECE, số dòng mỗi khoảng, ước lượng bất định và mã băm. |
| `README.md`, `reliability.png` | Báo cáo cùng biểu đồ của lần chạy. |

Giữ riêng dự đoán, nhãn và bộ tham số. Chỉ chia sẻ kết quả tổng hợp. Chưa chấm điểm Test.
