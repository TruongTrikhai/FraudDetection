# Ngày 20 · Giám sát khi nhãn đến sau 30 ngày

[Trang dự án](../../README.md) · [Theo dõi đầu vào](../day-19/README.md) · [Mô hình](../day-09/README.md) · [Hiệu chỉnh xác suất](../day-10/README.md)

**Kết quả ngày 16/12/2026.** Giữa hai tuần đủ dữ liệu, PR-AUC giảm từ 0,7007 xuống 0,5921 và Brier tăng từ 0,0160 lên 0,0234. Chưa đủ bằng chứng để xác định thời điểm hiệu chỉnh xác suất bắt đầu suy giảm. [Biểu đồ](performance.png) · [Thống kê theo ngày và tuần](metrics.json)

## Phần 1 · Nguồn điểm và giới hạn thời gian

Đã chạy lại Ngày 19 trong thư mục riêng. HTML và JSON đều khớp từng byte với bản đã công bố. Giữ nguyên cách chia tuần từ giây đầu tiên của Calibration để đối chiếu biến động đầu vào và hiệu năng trên cùng khoảng giao dịch.

Dùng điểm xác suất thô của LightGBM đã khóa từ phiên GPU 14 (M0). Chương trình kiểm tra SHA-256 của tệp dự đoán Calibration và tệp khóa mô hình trước khi đọc. Không lấy nhãn, điểm hoặc giao dịch từ Test.

- Giả định mỗi nhãn đến đúng sau 30 × 86.400 giây theo [cấu hình](../../config.yaml). Giao dịch tại giây `t` chỉ được đánh giá nếu `t + 2.592.000 ≤ thời điểm quan sát`. Những giao dịch cùng giây luôn chuyển trạng thái cùng nhau.
- Đây là phép đối chiếu hồi cứu trên điểm đã lưu. Mô hình đã học trên toàn bộ Train và việc chọn đặc trưng từng tham khảo Calibration. Phép đo mô phỏng độ trễ **ở bước giám sát**, chưa mô phỏng lại lịch nhãn lúc huấn luyện.
- Không dùng Platt cuối vì nó học từ toàn bộ Calibration. Các lượt hiệu chỉnh cuốn chiếu Ngày 10 cũng cần nhãn của các khối trước, trong khi cả Calibration ngắn hơn 30 ngày. Kết quả không ước lượng hiệu năng ngoài mẫu của Platt hay chính sách M4.

## Phần 2 · Cách nhận biết thay đổi

So từng tuần đủ 7 ngày và đã nhận đủ nhãn với tuần đầu tiên. Dùng ECE với 10 khoảng xác suất đều nhau làm chỉ số chính. Kiểm tra thêm 20 và 50 khoảng vì ECE nhạy với cách chia. Brier đo sai số xác suất tổng thể, PR-AUC và recall tại FPR ≤ 1% đo khả năng xếp hạng.

Quy ước thăm dò của Ngày 20 chỉ đánh dấu suy giảm khi khoảng bootstrap 95% của chênh lệch ECE10 nằm hoàn toàn trên 0 và cả ECE20, ECE50 đều tăng. Mỗi lần lấy mẫu độc lập các khối 24 giờ có hoàn lại trong từng tuần, cộng lại tổng xác suất dự báo và số ca gian lận theo từng khoảng rồi tính lại ECE. Dùng 5.000 lần lấy mẫu, seed 42. Mỗi tuần chỉ có 7 khối nên khoảng này mang tính tham khảo. Không dùng tuần ngắn hoặc tuần còn chờ nhãn để kết luận.

## Phần 3 · Khi nào có thể đánh giá

Mọi ngày giờ dưới đây đều là mốc giả lập năm 2000. Chương trình [lọc theo tuổi giao dịch](../../src/fraud_detection/delayed_labels.py) xác định số dòng đủ tuổi từ thời gian trước khi yêu cầu đọc điểm và nhãn. Tại một mốc bất kỳ, các giao dịch chưa xảy ra không được tính vào số đang chờ.

| Thời điểm quan sát | Sự kiện | Đủ tuổi | Đang chờ |
| --- | --- | ---: | ---: |
| 21/05 02:54:02 | Giao dịch cuối Calibration | 0 | 59.054 |
| 30/05 19:26:42 | Trước nhãn đầu một giây | 0 | 59.054 |
| 30/05 19:26:43 | Nhãn đầu tiên đến | 1 | 59.053 |
| 06/06 19:26:42 | Đủ nhãn tuần 1 | 23.132 | 35.922 |
| 13/06 19:26:42 | Đủ nhãn tuần 2 | 42.039 | 17.015 |
| 20/06 02:54:02 | Đủ nhãn toàn bộ Calibration | 59.054 | 0 |

Nếu không có nhãn, chỉ số được để trống. Nếu chỉ có một lớp, vẫn tính Brier và ECE, còn PR-AUC và recall tại giới hạn FPR được để trống. Mỗi chỉ số tuần được tính lại từ các giao dịch đủ tuổi trong tuần. Không lấy trung bình các chỉ số ngày.

## Phần 4 · Hiệu năng và sai lệch xác suất

![PR-AUC, Brier và ECE10 theo ngày giao dịch, kèm mốc nhận đủ nhãn của mỗi tuần](performance.png)

| Khoảng giao dịch | Giao dịch | Gian lận | PR-AUC ↑ | Recall tại FPR ≤ 1% ↑ | Brier ↓ | ECE10 ↓ | ECE20 ↓ | ECE50 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuần 1 | 23.132 | 780 | 0,700666 | 63,46% | 0,016039 | 0,005397 | 0,005670 | 0,006481 |
| Tuần 2 | 18.907 | 743 | 0,592139 | 47,11% | 0,023355 | 0,003635 | 0,004635 | 0,006827 |
| Tuần 3, chưa đủ 7 ngày | 17.015 | 538 | 0,535108 | 50,00% | 0,020229 | 0,003672 | 0,006888 | 0,008931 |
| Toàn kỳ | 59.054 | 2.061 | 0,623129 | 54,20% | 0,019589 | 0,003040 | 0,004514 | 0,005226 |

**Mốc so sánh đầu tiên là 13/06 lúc 19:26:42.** Tuần 2 có khả năng xếp hạng thấp hơn tuần 1. Brier tăng có thể đi cùng thay đổi về tỷ lệ gian lận và khả năng phân biệt. ECE10 tuần 2 trừ tuần 1 bằng **−0,001762**, với khoảng bootstrap 95% từ **−0,004169 đến +0,003126**. Khoảng này chứa 0. ECE20 giảm trong khi ECE50 tăng. Dữ liệu chỉ có hai tuần trọn vẹn nên chưa xác định được xu hướng dài hạn.

**Khoảng cần xem lại** là 24 giờ bắt đầu lúc 19:26:43 ngày 12/05. ECE10 cao nhất trong các khối ngày, đạt 0,016995. Xác suất dự báo trung bình là 3,21% trong khi 136 trên 2.771 giao dịch là gian lận (4,91%). Đến 19:26:42 ngày 12/06 mới có đủ nhãn cho khối này. Đây là đỉnh quan sát được khi rà lại từng ngày, chưa phải bằng chứng suy giảm kéo dài.

## Phần 5 · Tái lập và kiểm tra

Từ thư mục gốc, cần hai tệp riêng `calibration_predictions.parquet` và `locked_params.json` trong `artifacts/day-09-gpu/`. [Chương trình Ngày 20](../../src/fraud_detection/day20.py) mặc định đặt đồng hồ tại giây nhận nhãn cuối. Dùng `AS_OF` để xem một thời điểm sớm hơn và `REPORT_DIR` để lưu riêng kết quả.

```bash
make reproduce-day20
make reproduce-day20 AS_OF=2000-06-06T19:26:42 REPORT_DIR=artifacts/day-20-asof/week1
uv run --locked pytest -q tests/test_day20.py tests/test_day13.py
```

Trên Windows có thể dùng `mingw32-make` hoặc `uv run --locked python -X utf8 -m fraud_detection.day20`. Mỗi lần chạy sinh `README.md`, `metrics.json` và `performance.png`. Chỉ công bố số liệu gộp của lần chạy toàn kỳ.

- [Kiểm thử Ngày 20](../../tests/test_day20.py) bao gồm nhãn đến trễ, giao dịch cùng giây, thay đổi nhãn tương lai, dữ liệu một lớp, tuần chưa đủ và tín hiệu suy giảm giả lập. Đã đối chiếu sáu mốc trên dữ liệu thực. Các chỉ số toàn kỳ khớp Ngày 9, các ranh giới tuần khớp Ngày 19. Tính lại ECE bằng histogram NumPy cho từng ngày và tuần đều khớp.
- [Kiểm tra bảng kết quả Ngày 13](../../tests/test_day13.py) đối chiếu cả tám chính sách trong README với thống kê đã khóa. Đã tách khoảng chi phí B2 khỏi khoảng chênh lệch B2 trừ B2 và sửa cận dưới của B2 trừ M0. Không chạy lại suy luận Test.

Trên máy, 295 kiểm thử của dự án và 14 kiểm thử trong môi trường Evidently đều đạt. Bộ Evidently có 10 cảnh báo về API thư viện phụ thuộc sắp ngừng hỗ trợ. Ruff kiểm tra mã và định dạng đều đạt.
