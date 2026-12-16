# Ngày 19 · Theo dõi thay đổi phân phối đầu vào

[Trang dự án](../../README.md) · [Phân tập theo thời gian](../day-02/README.md) · [Mã giám sát](../../src/monitor.py)

**Kết quả ngày 16/12/2026.** Trong 431 cột đầu vào, **25 cột** vượt ngưỡng PSI ít nhất một lần. Năm cột vượt ngưỡng cả ba khoảng là `id_13`, `id_31`, `M1`, `M2` và `M3`. Nên kiểm tra trước cách ghi nhận các trường này và tỷ lệ thiếu theo nguồn dữ liệu.

[Báo cáo HTML](drift.html) · [Số liệu tổng hợp JSON](drift.json)

Trên GitHub, mở tệp HTML rồi chọn **Download raw file** và mở tệp đã tải bằng trình duyệt. Có thể chọn tuần, tìm tên cột, lọc cảnh báo, sắp xếp theo PSI, W1 chuẩn hóa, tỷ lệ thiếu hoặc tỷ lệ mức mới. Báo cáo hoạt động ngoại tuyến.

## Phần 1 · Cố định mốc so sánh

Lệnh `make reproduce-day19` kiểm tra SHA-256 của `merged.parquet` rồi dựng lại phân tập từ hai khóa thời gian và mã giao dịch. Chương trình đối chiếu thứ tự và thành viên với `split_index.parquet` nếu tệp này đã có. Chỉ khi phần đầu Parquet khớp chính xác với Train và Calibration, chương trình mới đọc các cột cần đo trong phần đó.

- Dùng cùng **413.378 giao dịch Train** làm mốc cho mọi tuần. Theo dõi **59.054 giao dịch Calibration** theo thứ tự thời gian. Không đọc cột nhãn, không lấy đặc trưng Test, không huấn luyện hoặc chấm điểm mô hình.
- Mỗi tuần dài 604.800 giây kể từ giây đầu tiên của Calibration. Khoảng thời gian gồm đầu trái, loại đầu phải. Giao dịch trùng giây ở ranh giới cùng sang tuần sau. Khoảng cuối dừng ngay sau giây cuối cùng có dữ liệu. Các ngày hiển thị đều là ngày giả lập.
- Loại `TransactionID`, `isFraud` và `TransactionDT` khỏi phép đo. Hai khóa chỉ phục vụ kiểm tra phân tập và chia tuần. Đồng hồ giao dịch tăng theo thời gian nên tự nó sẽ tạo một tín hiệu dịch chuyển khó diễn giải.
- [Môi trường riêng](../../monitoring/pyproject.toml) khóa Evidently 0.7.23 với pandas 2 trên Python 3.12. API và các ngày trước giữ nguyên môi trường đã khóa.

## Phần 2 · Cách đo và ngưỡng cảnh báo

Đã đo **1.293 giá trị PSI** trên 431 cột qua ba khoảng thời gian và **1.146 khoảng cách Wasserstein** trên 382 cột số. Mỗi dòng kết quả ứng với một cột và một tuần, luôn so với Train.

| Chỉ số | Quy ước |
| --- | --- |
| PSI cho 382 cột số | Chia theo các phân vị 10%, 20%, …, 90% của giá trị quan sát được trên Train. Tách riêng điểm cắt lặp lại, giá trị dưới miền Train, trên miền Train và giá trị thiếu. |
| PSI cho 49 cột phân loại | Gồm cột văn bản, `card1`–`card6`, `addr1`, `addr2` và `id_12`–`id_38`. Gộp các mức có tỷ lệ dưới 0,1% trên tổng số dòng Train. Tách riêng mức chưa gặp và giá trị thiếu. |
| Wasserstein bậc 1 (W1) | Đo khoảng cách trên giá trị số hiện có, bỏ ô thiếu. Báo cáo cả đơn vị gốc và giá trị chuẩn hóa theo độ lệch chuẩn tổng thể của Train, với mẫu số tối thiểu 0,001. Để trống khi một phía thiếu toàn bộ hoặc cột là phân loại. |

Mã chuyển các nhóm đã cố định sang mã phân loại rồi gọi `psi_stat_test` của Evidently. Nhờ vậy các giá trị của tuần đang đo không làm thay đổi mốc phân nhóm. Evidently thay tỷ lệ 0 bằng 0,0001 hoặc một phần triệu tỷ lệ dương nhỏ nhất bên đó nếu tỷ lệ này không quá 0,0001. Vì thế một nhóm mới có thể đóng góp nhiều vào PSI. `wasserstein_stat_test` trả về W1 chuẩn hóa.

Chương trình chỉ cảnh báo khi **PSI > 0,2** trước khi làm tròn. PSI bằng 0,2 không kích hoạt. W1 và tỷ lệ thiếu giúp giải thích biến động. [Kiểm thử](../../monitoring/tests/test_monitor.py) đối chiếu hai chỉ số với phép tính tay, kiểm tra ranh giới tuần, ngưỡng, cột hằng, giá trị thiếu, nhóm mới, tính độc lập với tuần sau và phạm vi đọc dữ liệu.

## Phần 3 · Kết quả và cách đọc cảnh báo

| Tuần | Bắt đầu giả lập | Đến trước | Giao dịch | Cột vượt ngưỡng | PSI cao nhất |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | 30/04 19:26:43 | 07/05 19:26:43 | 23.132 | 21 | 2,1368 |
| 2 | 07/05 19:26:43 | 14/05 19:26:43 | 18.907 | 12 | 0,8600 |
| 3, chưa đủ tuần | 14/05 19:26:43 | 21/05 02:54:03 | 17.015 | 6 | 2,2276 |

Tổng cộng có **39 lượt cảnh báo**. Một cột có thể vượt ngưỡng nhiều tuần. Tuần cuối chỉ có hơn 6 ngày nên số cảnh báo giảm chưa đủ để kết luận dữ liệu đang ổn định trở lại.

| Cột | PSI tuần 1 | PSI tuần 2 | PSI tuần 3 | Thiếu trên Train | Thiếu tuần 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `id_13` | 2,1368 | 0,8600 | 2,2276 | 76,92% | 84,11% |
| `id_31` | 1,2823 | 0,8145 | 0,7948 | 74,06% | 83,37% |
| `M1` | 0,3639 | 0,3090 | 0,2472 | 53,80% | 24,87% |
| `M2` | 0,3647 | 0,3093 | 0,2474 | 53,80% | 24,87% |
| `M3` | 0,3648 | 0,3103 | 0,2479 | 53,80% | 24,87% |

- **Ưu tiên kiểm tra `id_13`.** Cột này có PSI lớn nhất cả ba khoảng. Tuần cuối có PSI 2,2276 dù không xuất hiện mức phân loại mới. Cần kiểm tra tỷ trọng các mức đã có và dữ liệu thiếu.
- **Kiểm tra chung `M1`–`M3`.** Tỷ lệ thiếu của cả ba cột giảm từ 53,80% trên Train xuống 24,87% ở tuần 1. Các cảnh báo này có thể liên quan với nhau. Chưa thể xác định nguyên nhân chỉ từ PSI.
- **Theo dõi số tiền.** PSI của `TransactionAmt` lần lượt là 0,0114, 0,0104 và 0,0163. Cả ba đều dưới ngưỡng. W1 theo đơn vị số tiền lần lượt là 4,6055, 4,9550 và 6,4266.

Các chỉ số mô tả thay đổi của đầu vào thô. Chưa thể suy ra tỷ lệ gian lận, chi phí hay chất lượng hiệu chỉnh xác suất thay đổi. Phần đánh giá với nhãn đến trễ thuộc Ngày 20.

## Phần 4 · Tái lập và đối chiếu

Từ thư mục gốc, dùng Python 3.12, uv và GNU Make với dữ liệu riêng của Ngày 1. Chương trình có thể dựng lại Parquet từ hai bảng train trong `data/raw/` nếu thiếu tệp đã ghép.

```bash
make reproduce-day19
uv run --project monitoring --locked python -m pytest -c monitoring/pyproject.toml monitoring/tests
```

Máy Windows dùng MinGW có thể chạy `mingw32-make reproduce-day19`. Nếu thiếu Make, chạy `uv run --project monitoring --locked python -X utf8 src/monitor.py`. Kết quả ở `artifacts/day-19/` gồm `README.md`, `drift.html` và `drift.json`. HTML và JSON chỉ gồm thống kê theo cột và tuần, không chứa bản ghi giao dịch hoặc danh sách giá trị phân loại.

Hai lần chạy trên máy cho cùng toàn bộ PSI, W1 và quyết định cảnh báo. Tính lại độc lập từ tần suất nhóm cho cả năm cột cảnh báo liên tục và dùng SciPy kiểm tra W1 của `TransactionAmt` đều khớp với Evidently. Đã kiểm tra HTML trên Chrome ở chiều rộng 1.420 px và 390 px, gồm chọn tuần, lọc cảnh báo, tìm cột, sắp xếp và cuộn bảng. Cả 14 kiểm thử giám sát và 285 kiểm thử dự án đều đạt.
